# Predicting Scheduled Airline Service Availability

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/milenaghandilyan/Airport-Scheduled-Service-Prediction/blob/main/Airport_Service_Prediction.ipynb)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E)
![Task](https://img.shields.io/badge/Binary_classification-006D77)

**Milena Ghandilyan and Arpi Dodoyan** · Algorithms and Programming Systems

Can we tell whether an airport has scheduled airline service from its location, elevation and facility type? We trained four classifiers on data collected from OurAirports and compared them with a baseline that always predicts no service.

> Our logistic regression model identified **39 of 48 airports with scheduled service** in the test set. It also flagged 39 airports without service. That gives us **81.25% recall** and **50% precision**.

[Notebook](Airport_Service_Prediction.ipynb) · [Data collection](#data-collection) · [Model selection](#model-selection) · [Test results](#test-results) · [All 24 charts](images/) · [Run the project](#run-the-project)

![Geographical distribution of sampled airports by scheduled service](images/airport-map.png)

## Data collection

We used Python Requests and BeautifulSoup to scrape two kinds of HTML pages on the same website.

1. [OurAirports directory, first page](https://ourairports.com/airports.html?start=0) — We extracted airport names and links from the page headings. Changing the `start` parameter let us collect links from different parts of the directory.
2. [London Heathrow Airport (EGLL)](https://ourairports.com/airports/EGLL/) — This is one of the airport pages in our dataset. We read the table on each airport page to collect fields such as coordinates, elevation, facility type and airline service status.

The scraper collected **8,350 links** and saved **6,496 raw records**. After removing duplicates and retaining records with valid service labels, we had **5,500 observations** for modeling.

| Role | Variables |
|---|---|
| Numerical inputs | Latitude, longitude, elevation in feet |
| Categorical inputs | Country and facility type |
| Target | `airline_service` equals 1 for scheduled service and 0 for no scheduled service |

## What stands out in the data?

Only **325 of 5,500 facilities (5.91%)** had scheduled service. The proportion varied sharply by facility type. All 115 large airports in our sample had service, compared with 142 of 326 medium airports and 51 of 3,024 small airports.

![Scheduled service availability by facility type](images/service-by-facility.png)

## Model selection

We used a stratified split to keep the proportion of airports with service similar across training (3,850), validation (825) and test (825) sets. The preprocessing pipeline handled missing values, scaled numerical features and one-hot encoded categorical features. We used five-fold stratified cross-validation and grid search to tune the classifiers.

### Validation results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| **Logistic regression** | 94.67% | 53.85% | **71.43%** | **0.614** |
| Random forest | **95.88%** | **74.19%** | 46.94% | 0.575 |
| Decision tree | 94.67% | 56.10% | 46.94% | 0.511 |
| K-nearest neighbors | 94.67% | 57.14% | 40.82% | 0.476 |
| Majority baseline | 94.06% | 0.00% | 0.00% | 0.000 |

Random forest made fewer false alarms. We chose **logistic regression** with balanced class weights and `C = 0.1` because it found more airports with service and achieved the highest validation F1 score.

## Test results

| Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---:|---:|---:|---:|---:|---:|
| 94.18% | 50.00% | 81.25% | 0.619 | 0.9129 | 0.730 |

| Test predictions | ROC curve |
|:---:|:---:|
| ![39 true positives, 39 false positives, 9 false negatives and 738 true negatives](images/test-confusion-matrix.png) | ![Logistic regression test ROC curve](images/test-roc.png) |

**Why accuracy alone is misleading.** Predicting no service for every airport would also give 94.18% accuracy because 777 of the 825 test airports had no service. The baseline would miss all 48 airports with service. Our model missed nine.

## Which feature mattered most?

Facility type had the highest permutation importance. Shuffling it reduced validation F1 much more than shuffling any other input. This measures how much the fitted model relies on that feature.

![Permutation importance of the five model inputs](images/permutation-importance.png)

## Limitations and next steps

The sample covers selected directory pages. Its service rate may differ from the worldwide rate. The test set contains only 48 positive cases, so a few errors can noticeably change recall. A useful next experiment would be to choose a probability threshold on the validation set that reduces false alarms while retaining high recall, then evaluate it on a fresh sample.

## Project files

| File | Contents |
|---|---|
| [Project notebook](Airport_Service_Prediction.ipynb) | Scraping, cleaning, exploration, training and evaluation |
| [Visualization gallery](images/) | 24 figures exported from the notebook |
| [Airport links](data/airport_links.csv) | 8,350 links collected for scraping |
| [Raw records](data/airports_raw.csv) | 6,496 airport records |
| [Cleaned data](data/airports_cleaned.csv) | 5,500 observations used for modeling |
| [Saved pipeline](models/airport_service_model.joblib) | Fitted preprocessing and logistic regression model |
| [Python dependencies](requirements.txt) | Packages used by the notebook |

## Run the project

### Train in Google Colab

Upload the notebook to [Colab](https://colab.research.google.com/). To train on the same data without scraping, copy `data/airports_cleaned.csv` to `MyDrive/Airport_ML_Project/` in Google Drive and run Part II from its Drive setup cells onward. Back up any saved model in that folder before retraining.

To collect fresh data, run Part I with a fresh Drive folder. The initial sample cells can overwrite earlier CSVs. Live records and random sampling can change the results.

### Predict with the saved model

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
