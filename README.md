# Countries: what makes people live longer?

Final project · Introduction to Python and Machine Learning · **Topic 11** · Team 4

**Team (first names only):** Jakub, Katia, Alesia
**Website:** https://final-project-life-expectancy-rf46vsh6rqxcwyzsqedtba.streamlit.app

## Our question
Which is most strongly connected with how long people live in a country: money (GDP per person),
health spending, doctors, education, clean water or living in cities?
And can we predict a country's life expectancy from these numbers?

## Our hypothesis (written before we looked at the data)
1. **Money matters most, but with diminishing returns.** Life expectancy rises quickly with GDP per person in poor
   countries and only slowly in rich ones, so log(GDP) will fit much better than GDP itself.
2. **Clean water will be one of the strongest single indicators**, about as strong as log(GDP), because in the
   poorest countries it decides whether children survive.
3. **Doctors and health spending will look important on their own, but add little once GDP is in the model**,
   because rich countries simply have more of everything (correlation is not causation).
4. **Regions differ a lot** (Sub-Saharan Africa lowest, Europe highest), so an ANOVA by region will be significant.
5. A linear regression with log(GDP) and 4-5 other indicators will predict life expectancy with an average error
   (MAE) of about **3-4 years**, much better than the baseline "always the world average" (about 6-7 years).

## Data plan
- **Source:** World Bank Open Data (data.worldbank.org), one CSV file per indicator (the "Download CSV" button):

  | Indicator | World Bank code |
  |---|---|
  | Life expectancy at birth (years) - **the target** | SP.DYN.LE00.IN |
  | GDP per person, PPP (constant international $) | NY.GDP.PCAP.PP.KD |
  | Current health expenditure per person (US$) | SH.XPD.CHEX.PC.CD |
  | Physicians per 1 000 people | SH.MED.PHYS.ZS |
  | People using at least basic drinking water (% of population) | SH.H2O.BASW.ZS |
  | Urban population (% of total) | SP.URB.TOTL.IN.ZS |
  | School enrollment, secondary (% gross) | SE.SEC.ENRR |

- **Year:** 2019, the last year before COVID-19 (COVID lowered life expectancy in 2020-2021 in a very uneven way).
  Some indicators (doctors, schooling) are not measured every year, so for those we take the most recent value
  from 2015-2019 and say so on the website.
- **Joining:** by the 3-letter country code (`merge`). Each download also contains a country metadata file with the
  region and income group; rows with no region are aggregates ("World", "European Union", "High income"...),
  and we remove them.
- **Minimum:** 150 countries after cleaning. We write down how many countries we lose because of missing values.
- **Files:** the raw downloads go to `data/raw/`; `load_data()` in `tools.py` reads, joins and cleans them.

## Who did what

| Member | What they did |
|---|---|
| Katya | [set up the repository, wrote load_data() in tools.py and the data cleaning, built most of app.py] |
| Jakub | [collected the data, trained the model and the baseline, wrote the Keras notebook] |
| Alesia | [wrote the question and hypothesis, described the data source, wrote section H (limitations, surprises, where the AI was wrong), checked the website and edited the README] |
| All three | discussed the question, chose the test and the model, prepared the presentation |

## Files
- `app.py`: the website (Streamlit)
- `tools.py`: `load_data()` reads and cleans the files in `data/`
- `keras_part.ipynb`: the Keras network (runs on our computers, not on the website), saves to `results/`
- `data/`: the raw World Bank CSV files
- `results/`: made by the notebook

Run locally: `pip install -r requirements.txt`, then `streamlit run app.py`
