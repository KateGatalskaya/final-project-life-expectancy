"""tools.py - reading and cleaning our World Bank data (topic 11: what makes people live longer?).

app.py and keras_part.ipynb both call load_data(), so the website and the notebook use exactly the same table.
"""
import numpy as np
import pandas as pd

RAW = "data/raw/"
YEAR = 2019                 # the last year before COVID-19 (see the README)
FIRST_YEAR = 2015           # for indicators that are not measured every year: the newest value from 2015-2019

# file name in data/raw/  ->  the short column name we use everywhere
INDICATORS = {
    "life_expectancy": "life_expectancy",   # years - the TARGET
    "gdp_per_person": "gdp",                # GDP per person, PPP, constant international $
    "health_spending": "health_spending",   # health spending per person, US$
    "doctors": "doctors",                   # physicians per 1 000 people
    "water": "water",                       # % of people with at least basic drinking water
    "urban": "urban",                       # % of people living in cities
    "school": "school",                     # secondary school enrollment, % gross (can be > 100!)
}


def read_indicator(file_name):
    """Read ONE World Bank file and return one value per country: the newest value from FIRST_YEAR..YEAR."""
    raw = pd.read_csv(RAW + file_name + ".csv", skiprows=4)     # the first 4 lines are a title, not the table
    years = [str(year) for year in range(FIRST_YEAR, YEAR + 1)]  # the columns "2015" ... "2019"
    table = raw[["Country Code"] + years].set_index("Country Code")
    newest = table.ffill(axis=1)[str(YEAR)]                      # fill each gap from the left -> column 2019 = the newest value
    return newest


def load_data(steps=None):
    """Read the 7 raw files + the country list, join them, clean them, return one row per country.

    If you give it an empty list as steps, it writes into it how many rows are left after each step
    (the website shows this table in section 2).
    """
    if steps is None:
        steps = []                                                 # nobody wants the report -> a throwaway list
    # 1. one column per indicator; pandas lines them up by the 3-letter country code (the index)
    columns = {short: read_indicator(file) for file, short in INDICATORS.items()}
    data = pd.DataFrame(columns)

    # 2. add the country name, region and income group from the metadata file (merge = join by the code)
    countries = pd.read_csv(RAW + "countries.csv")
    countries = countries.rename(columns={"Country Code": "code", "TableName": "country",
                                          "Region": "region", "IncomeGroup": "income_group"})
    countries["country"] = countries["country"].replace({"Naoero": "Nauru"})   # the file uses the local name of Nauru
    data = countries[["code", "country", "region", "income_group"]].merge(
        data, left_on="code", right_index=True, how="left")
    steps.append(("all rows in the World Bank files", len(data)))

    # 3. remove the rows that are NOT countries ("World", "European Union", "High income"...):
    #    in the metadata file the aggregates are the only rows with no region
    data = data[data["region"].notna()]
    steps.append(("after removing aggregates (World, EU, High income...)", len(data)))

    # 4. without the target the row is useless -> drop it
    data = data[data["life_expectancy"].notna()]
    steps.append(("after removing countries with no life expectancy", len(data)))

    # 5. missing values in the inputs: we drop a country if it misses GDP or water (our two main inputs);
    #    for the others we fill in the median of the country's REGION (a poor African country gets an African value,
    #    not the world median). The column *_filled remembers which values we filled in, so we can show it.
    data = data.dropna(subset=["gdp", "water"])
    steps.append(("after removing countries with no GDP or no water data", len(data)))
    for column in ["health_spending", "doctors", "urban", "school"]:
        data[column + "_filled"] = data[column].isna()
        data[column] = data[column].fillna(data.groupby("region")[column].transform("median"))

    # 6. new columns: GDP and health spending differ x100 between countries -> the logarithm makes them "even"
    data["log_gdp"] = np.log10(data["gdp"])                       # 3 = 1 000 $, 4 = 10 000 $, 5 = 100 000 $
    data["log_health_spending"] = np.log10(data["health_spending"])

    # 7. tidy up: rounded numbers, a clean index
    data = data.round(3).reset_index(drop=True)
    return data
