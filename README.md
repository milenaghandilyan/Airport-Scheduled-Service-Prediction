# Predicting scheduled airline service availability

**Milena Ghandilyan and Arpi Dodoyan** · Algorithms and Programming Systems

Can we identify airports with scheduled airline service using only location and facility information? Our logistic regression model identified **39 of 48** airports with service in the test set. It also flagged 39 airports without service, so half of its positive predictions were correct.

[Explore the notebook, plots and saved results](Airport_Service_Prediction.ipynb)

## Data and approach

We scraped 6,496 records from [OurAirports](https://ourairports.com/) and retained 5,500 unique observations with valid labels. We used latitude, longitude, elevation in feet, country and facility type to predict `airline_service` (1 for scheduled service, 0 otherwise).

We compared logistic regression, K-nearest neighbors, a decision tree and a random forest against a dummy classifier. We used stratified cross-validation and grid search to tune the models, then selected class-weighted logistic regression (C = 0.1).

## Held-out test results

| Actual status | Predicted service | Predicted no service |
|---|---:|---:|
| Service | 39 | 9 |
| No service | 39 | 738 |

Accuracy was 94.18%. Predicting no service for every airport would also score 94.18% because 777 of 825 airports had no service. That baseline would miss every airport with service. This is why we also report precision (50%), recall (81.25%), F1 (0.619), ROC-AUC (0.9129) and average precision (0.730).

## Project files

| File | Contents |
|---|---|
| [Airport links](data/airport_links.csv) | 8,350 links collected for scraping |
| [Raw records](data/airports_raw.csv) | 6,496 airport records |
| [Cleaned data](data/airports_cleaned.csv) | 5,500 observations used for modeling |
| [Saved pipeline](models/airport_service_model.joblib) | Fitted preprocessing and logistic regression model |
| [Python dependencies](requirements.txt) | Packages used by the notebook |

## Run the notebook in Google Colab

Upload the notebook to [Colab](https://colab.research.google.com/). To train on the same data without scraping, copy `data/airports_cleaned.csv` to `MyDrive/Airport_ML_Project/` in Google Drive and run Part II from its Drive setup cells onward. Back up any saved model in that folder before retraining.

To collect fresh data, run Part I with a fresh Drive folder. The initial sample cells can overwrite earlier CSVs. Live records and random sampling can change the results.

## Predict with the saved model

From the repository root, install the dependencies in a fresh Python environment with `python -m pip install -r requirements.txt scikit-learn==1.6.1`. The saved pipeline uses scikit-learn 1.6.1. Only load Joblib files from a trusted source.

```python
import joblib
import pandas as pd

model = joblib.load("models/airport_service_model.joblib")
airports = pd.read_csv("data/airports_cleaned.csv").head(5).copy()
features = ["latitude", "longitude", "elevation_ft", "country", "facility_type"]
airports["prediction"] = model.predict(airports[features])
print(airports[["airport_name", "prediction"]])
```

A prediction of 1 means scheduled service is predicted. This example demonstrates inference on five existing records. The metrics above come from the held-out test set.
