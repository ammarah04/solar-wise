# SolarWise: Solar Panel Sizing and Savings Advisor

## What is this?

SolarWise is a web app for homes in Pakistan. The user logs in and enters a city,
monthly electricity use (kWh) and roof area. The app predicts solar power for that
city, compares system sizes and recommends one. It shows yearly savings, payback
time and an error range.

Machine learning predicts solar output and household demand. A simple calculation
layer turns those predictions into sizes, savings and payback.

This is an estimate tool. It is not an engineering design.

## Main features

- Login and register (passwords are salted and hashed)
- Any city in the world, with live weather from the Open-Meteo API
- Fallback mode if the internet fails (cached copy, then saved dataset)
- Recommended size, savings range, payback and 25-year gain
- Dashboard with 4 charts, a 7-day generation forecast and a history tab
- Editable import rate, export rate and system cost
- Warning for cities outside Pakistan

## Machine learning part

| Item | What we did |
|---|---|
| Datasets | 3 Kaggle datasets and 1 live API (Open-Meteo), each over 10,000 rows |
| Features | 13 new features (6 solar, 7 demand) |
| Feature selection | Mutual information and Decision Tree importance |
| Models | Decision Tree, kNN, ANN (neural network) |
| Evaluation | MAE, RMSE, R2, timing, baseline, Wilcoxon test, error analysis |
| Extra | K-Means vs EM on daily demand patterns |
| Check | Compared with PVGIS on unseen cities, then fitted a calibration factor (0.89) |

Main results:
- Solar: ANN is best (MAE 20.28, R2 0.962). The Decision Tree is very close.
- Demand: the three models are not significantly different (Wilcoxon p above 0.05).

## Folder guide

| Folder | What is inside |
|---|---|
| `app/` | Backend (FastAPI), sizing logic, weather code |
| `app/static/` | The web page |
| `notebooks/` | Step-by-step notebooks (data check, cleaning, features, selection, models, errors, plots, sizing, validation) |
| `models/` | Saved trained models |
| `data/clean/` | Cleaned data, predictions and results |
| `data/raw/` | Open-Meteo data only (see below) |
| `figures/` | The 14 plots |

## How to run the app

1. Install Python 3.11 (Anaconda is fine).
2. Open a terminal in the project folder and run:

```
python -m pip install -r requirements.txt
cd app
python -m uvicorn server:app --port 8000
```

3. Open http://127.0.0.1:8000/app/ in your browser.
4. Create an account, log in, and try a city.

API docs page: http://127.0.0.1:8000/docs

## Datasets

The big raw files are not in this repo. To re-run the notebooks, download these
and put the files in `data/raw/`:

1. Solar Power Generation Data (Kaggle: anikannal/solar-power-generation-data)
2. Household Electric Power Consumption (Kaggle: uciml/electric-power-consumption-data-set)
3. Renewable Power Generation and Weather Conditions (Kaggle: pythonafroz/renewable-power-generation-and-weather-conditions)
4. Open-Meteo hourly weather for 5 Pakistani cities (already included)

Weather data by Open-Meteo.com (CC BY 4.0).

## Limits (please read)

- Solar models learned from 2 Indian plants (about 34 days). The demand model learned from one French home. Neither is Pakistani data.
- The import rate, export rate and system cost in the app are placeholders. Replace them with current official rates and a real installer quote.
- The calibration factor was fitted on 3 cities only.
- Dataset 3 was collected and checked but not used for training.
- Login is basic (no token expiry, no HTTPS). It is fine for a demo, not for real use.