"""app.py - our final project website: what makes people live longer? (topic 11)

The six sections are the six parts of our 10-minute presentation - we present from top to bottom.
Run it on your computer with:   streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools import load_data

st.set_page_config(page_title="What makes people live longer?", page_icon="🌍")

# readable names for the columns (used on the charts and the sliders)
NAMES = {
    "life_expectancy": "life expectancy (years)",
    "log_gdp": "GDP per person (log10 of $)",
    "gdp": "GDP per person ($, PPP)",
    "water": "basic drinking water (% of people)",
    "doctors": "doctors per 1 000 people",
    "log_health_spending": "health spending per person (log10 of $)",
    "urban": "urban population (%)",
    "school": "secondary school enrollment (%)",
}


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    steps = []
    data = load_data(steps)
    return data, steps


@st.cache_resource                      # train the models ONCE
def train_models(data, features, target):
    X_train, X_test, y_train, y_test = train_test_split(data[features], data[target], test_size=0.25, random_state=0)
    linear = LinearRegression().fit(X_train, y_train)
    mlp = make_pipeline(StandardScaler(),                                   # an MLP needs scaled inputs!
                        MLPRegressor(hidden_layer_sizes=(16,), alpha=1.0, max_iter=5000, random_state=0))
    mlp.fit(X_train, y_train)
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)        # "always guess the mean"
    return linear, mlp, baseline, X_test, y_test


data, steps = get_data()
FEATURES = ["log_gdp", "water", "doctors", "log_health_spending", "urban", "school"]
TARGET = "life_expectancy"

st.title("🌍 What makes people live longer?")
st.caption("Final project · Introduction to Python and ML · Topic 11 · Team 4: Jakub, Katia, Alesia")

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1️⃣ Our question")
st.markdown("""
**Question:** which is most strongly connected with life expectancy: money, health spending, doctors,
education, clean water or cities? And can we predict a country's life expectancy from these numbers?

**What we expected (our hypothesis, written in the README before we looked at the data):**
money matters most but with diminishing returns (so log GDP works better than GDP), clean water is
about as strong as money, doctors and health spending add little once GDP is known, regions differ a lot,
and a linear regression gets within 3-4 years on average.
""")

# ---------------------------------------------------------------- 2. the data (2 min)
st.header("2️⃣ Our data")
st.markdown(f"""
**Source:** [World Bank Open Data](https://data.worldbank.org): 7 indicator files downloaded as CSV
(life expectancy, GDP per person PPP, health spending per person, doctors per 1 000, basic drinking water,
urban population, secondary school enrollment) plus the World Bank's country list with regions.
**Year:** 2019, the last year before COVID-19. Doctors and schooling are not measured every year,
so we took the newest value from 2015-2019.

**What we had to clean** (all in `load_data()` in `tools.py`):
- each file starts with 4 lines of title before the table → `skiprows=4`
- one file per indicator, one column per year → keep 2015-2019, take the newest value, join the 7 files by the country code
- the files also contain groups that are not countries ("World", "European Union", "High income"...):
  we found them because they have **no region** in the country list
- missing values: countries without GDP or water data are removed; missing doctors / health spending /
  schooling are filled with the **median of the region**
""")
st.table(pd.DataFrame(steps, columns=["step", "rows left"]))
filled = {column: int(data[column + "_filled"].sum()) for column in ["doctors", "health_spending", "school"]}
st.write(f"Values filled with the regional median: {filled}")
st.markdown("""
**A strange value we found:** the Central African Republic has a life expectancy of **31.5 years** in 2019 in the
World Bank file, but 52.3 in 2018 and 50.6 in 2020. We kept it (it is the official number, probably a year of
violence in the UN estimates), but it is the biggest outlier in our data, so the model cannot predict it.
""")
st.write(f"**{len(data)} countries**, {len(FEATURES)} inputs + the target")
st.dataframe(data[["country", "region", TARGET, "gdp", "water", "doctors", "health_spending", "urban", "school"]].head(10))

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.header("3️⃣ What the data shows")
st.dataframe(data[[TARGET, "gdp", "water", "doctors", "health_spending", "urban", "school"]].describe().round(1))

# chart 1: life expectancy vs GDP, with a widget for the log scale
log_scale = st.checkbox("Log scale for GDP", value=True)
fig, ax = plt.subplots()
ax.scatter(data["gdp"], data[TARGET], alpha=0.6)
if log_scale:
    ax.set_xscale("log")
ax.set_xlabel(NAMES["gdp"])
ax.set_ylabel(NAMES[TARGET])
ax.set_title("Life expectancy vs GDP per person (2019)")
st.pyplot(fig)
st.caption("With a normal scale the points make a curve that flattens for rich countries; "
           "with a log scale they lie almost on a straight line, which a linear regression can use.")

# chart 2: life expectancy by region
order = data.groupby("region")[TARGET].median().sort_values().index
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.boxplot([data[data["region"] == region][TARGET] for region in order], orientation="horizontal")
ax.set_yticks(range(1, len(order) + 1), order)
ax.set_xlabel(NAMES[TARGET])
ax.set_title("Life expectancy by region")
st.pyplot(fig)

# chart 3: correlation heatmap
corr = data[[TARGET] + FEATURES].corr()
fig, ax = plt.subplots(figsize=(7, 6))
image = ax.imshow(corr, cmap="RdBu", vmin=-1, vmax=1)
labels = [NAMES[column].split(" (")[0] for column in corr.columns]
ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
ax.set_yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(image)
ax.set_title("Correlations between the indicators")
st.pyplot(fig)
st.caption("The inputs are also strongly correlated with EACH OTHER: rich countries have more doctors, "
           "more water, more cities. That is why one indicator alone cannot be called 'the cause'.")

# chart 4: any indicator, chosen with a selectbox, coloured by region
column = st.selectbox("Choose an indicator", FEATURES, format_func=lambda c: NAMES[c])
fig, ax = plt.subplots()
for region, group in data.groupby("region"):
    ax.scatter(group[column], group[TARGET], alpha=0.7, label=region, s=20)
ax.set_xlabel(NAMES[column])
ax.set_ylabel(NAMES[TARGET])
ax.set_title(f"Life expectancy vs {NAMES[column].split(' (')[0]}")
ax.legend(fontsize=7)
st.pyplot(fig)

# test 1: correlation of each indicator with life expectancy
st.subheader("Test 1: which indicator is the strongest? (Pearson correlation)")
rows = []
for feature in FEATURES:
    r, p = stats.pearsonr(data[feature], data[TARGET])
    rows.append({"indicator": NAMES[feature], "r": round(r, 2), "p-value": f"{p:.1e}"})
corr_table = pd.DataFrame(rows).sort_values("r", ascending=False)
st.table(corr_table)
st.markdown(f"""
H₀ for each row: there is no linear connection between the indicator and life expectancy (r = 0).
All p-values are far below 0.05, so every indicator is connected. The strongest is
**{corr_table.iloc[0]['indicator']}** (r = {corr_table.iloc[0]['r']}).
""")

# test 2: ANOVA - is the mean life expectancy the same in all regions?
st.subheader("Test 2: do regions differ? (ANOVA)")
groups = [group[TARGET] for _, group in data.groupby("region")]
anova = stats.f_oneway(*groups)
st.markdown(f"""
**H₀:** the mean life expectancy is the same in all {len(groups)} regions. p-value = **{anova.pvalue:.1e}**.
{"We reject H₀: in which part of the world you live is strongly connected with how long you live." if anova.pvalue < 0.05
 else "We cannot reject H₀: the regions do not differ significantly."}
""")

# ---------------------------------------------------------------- 4. our model (2 min)
st.header("4️⃣ Our model")
linear, mlp, baseline, X_test, y_test = train_models(data, FEATURES, TARGET)
mae_linear = mean_absolute_error(y_test, linear.predict(X_test))
mae_mlp = mean_absolute_error(y_test, mlp.predict(X_test))
mae_baseline = mean_absolute_error(y_test, baseline.predict(X_test))
col1, col2, col3 = st.columns(3)
col1.metric("Linear regression: MAE", f"{mae_linear:.1f} years")
col2.metric("MLP regressor: MAE", f"{mae_mlp:.1f} years")
col3.metric("Baseline (always the mean)", f"{mae_baseline:.1f} years")
st.markdown(f"""
We split the {len(data)} countries into 75% training and 25% test ({len(y_test)} countries), `random_state=0`.
The metric is the **mean absolute error (MAE) in years**: on average, how many years the prediction is off
for a country the model has never seen.
""")

st.markdown("**What the linear regression learned** (how many years one unit more of each input adds, "
            "if all the other inputs stay the same):")
coefficients = pd.DataFrame({"input": [NAMES[f] for f in FEATURES], "years per unit": linear.coef_.round(2)})
st.table(coefficients)
st.caption("Careful: log GDP is on a log10 scale, so +1 means 'ten times richer'. The inputs have different units, "
           "so the coefficients cannot be compared with each other directly.")

st.subheader("Countries that live much longer or shorter than the model expects")
predicted = cross_val_predict(LinearRegression(), data[FEATURES], data[TARGET], cv=5)   # each country predicted by a model that did not see it
surprise = data[["country", "region", TARGET]].assign(predicted=predicted.round(1))
surprise["difference"] = (surprise[TARGET] - surprise["predicted"]).round(1)
col1, col2 = st.columns(2)
col1.write("**Live longer than expected**")
col1.dataframe(surprise.nlargest(5, "difference"), hide_index=True)
col2.write("**Live shorter than expected**")
col2.dataframe(surprise.nsmallest(5, "difference"), hide_index=True)

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")                # made by keras_part.ipynb on our computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    metric = keras_results["metric"]
    col1, col2 = st.columns(2)
    col1.metric(f"Keras network: {metric}", f"{keras_results['keras_score']:.2f}")
    col2.metric(f"{keras_results['sklearn_model']}: {metric}", f"{keras_results['sklearn_score']:.2f}")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb")
    st.image("results/keras_learning_curve.png")
    better = "beat" if keras_results["keras_score"] < keras_results["sklearn_score"] else "did not beat"
    st.markdown(f"The network **{better}** the linear regression on the same test countries. "
                "We only have 197 countries, which is very little data for a neural network, so it can't learn much more than a simple model.
                The links between our factors and life expectancy are mostly straight-line (richer countries and cleaner water mean longer lives), and linear regression already captures that.
                A network has many more parameters, so on so few examples it partly memorizes noise instead of finding new patterns: why? (only ~150 training countries; is the validation line going up = overfitting?)")
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.header("5️⃣ Try it yourself")
st.write("Describe a country, and the linear regression predicts its life expectancy.")
gdp = st.slider("GDP per person ($, PPP)", 500, 120000, int(data["gdp"].median()), step=500)
values = {"log_gdp": np.log10(gdp)}
for feature in FEATURES[1:]:                                     # one slider per other input column
    if feature == "log_health_spending":
        spending = st.slider("Health spending per person ($)", 10, 10000, int(data["health_spending"].median()), step=10)
        values[feature] = np.log10(spending)
    else:
        values[feature] = st.slider(NAMES[feature], float(data[feature].min()), float(data[feature].max()),
                                    float(data[feature].median()))
new_row = pd.DataFrame([values])[FEATURES]                       # a table with ONE row and the right columns
prediction = linear.predict(new_row)[0]
st.metric("The model predicts", f"{prediction:.1f} years")
closest = data.iloc[(data[TARGET] - prediction).abs().argsort()[:3]]["country"].tolist()
st.caption(f"Real countries with a similar life expectancy: {', '.join(closest)}")

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.header("6️⃣ Is our result real?")
st.markdown("""
- **Limitations of our data:** one year only (2019); doctors and schooling are sometimes 3-4 years older;
  20 countries had to be removed because GDP or water was missing, and they are not random ones
  (e.g. Cuba, North Korea, Venezuela, Yemen, South Sudan, Eritrea), so the poorest and most closed countries
  are under-represented; some missing values were filled with regional medians.
- **Limitations of our model:** correlation is not causation: rich countries have more of everything, so the model
  cannot tell us whether doctors or money or water *make* people live longer. The inputs are strongly correlated
  with each other, so the individual coefficients are unstable. With ~200 countries the test set is only ~50
  countries, so the MAE changes with the random split.
- **What surprised us:** Clean drinking water predicted life expectancy almost as well as GDP (r = 0.80 vs 0.84).
    We expected health spending or the number of doctors to matter more. We were also surprised that a simple linear regression beat the neural network.
- **What the AI got wrong (and how we noticed):** The AI first read 'Team 4' as Topic 4 (rock, paper, scissors) and almost built the wrong project. It also kept trying to create the GitHub repository itself, which it had no permission to do, so we had to create it ourselves. We had to check its assumptions and not trust it blindly.
- **With more time we would:** use several years (does life expectancy follow GDP growth?), add more indicators
  (e.g. child mortality, HIV), and try a model per region.
""")
