# Predicting Scheduled Airline Service Availability

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/milenaghandilyan/Airport-Scheduled-Service-Prediction/blob/main/Airport_Service_Prediction.ipynb)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E)
![Task](https://img.shields.io/badge/Binary_classification-006D77)

**Milena Ghandilyan and Arpi Dodoyan** · Algorithms and Programming Systems

Can we tell whether an airport has scheduled airline service from its location, elevation and facility type? We trained four classifiers on data collected from OurAirports and compared them with a baseline that always predicts no service.

> Our logistic regression model identified **39 of 48 airports with scheduled service** in the test set. It also flagged 39 airports without service. That gives us **81.25% recall** and **50% precision**.

[Notebook](Airport_Service_Prediction.ipynb) · [Data collection](#data-collection) · [Model selection](#model-selection) · [Test results](#test-results) · [All 24 charts](images/) · [Repository structure](#repository-structure) · [Run the project](#run-the-project)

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

## Repository structure

- [Airport_Service_Prediction.ipynb](Airport_Service_Prediction.ipynb) — full analysis with saved outputs
- [data/](data/) — datasets at each stage
  - [airport_links.csv](data/airport_links.csv) — 8,350 directory links
  - [airports_raw.csv](data/airports_raw.csv) — 6,496 scraped records
  - [airports_cleaned.csv](data/airports_cleaned.csv) — 5,500 observations ready for training
- [images/](images/) — 24 charts and a [figure index](images/README.md)
- [models/](models/) — trained model
  - [airport_service_model.joblib](models/airport_service_model.joblib) — fitted preprocessing and logistic regression pipeline
- [requirements.txt](requirements.txt) — Python dependencies
- [README.md](README.md) — project overview and instructions
- [.gitignore](.gitignore) — files excluded from version control

## Run the project

**To review the results**, open the [notebook](Airport_Service_Prediction.ipynb) or [chart gallery](images/). The saved outputs are visible without running any code.

### Train in Colab without Google Drive

1. [Open the notebook in Colab](https://colab.research.google.com/github/milenaghandilyan/Airport-Scheduled-Service-Prediction/blob/main/Airport_Service_Prediction.ipynb) and go to **Part II → 1. Problem Definition**.
2. Skip the first three code cells in Part II. They mount Drive, list the project folder and load the CSV. Insert a new code cell immediately above the cell that prints **Dataset shape** and run this instead.

```python
import pandas as pd

SAVE_DIR = "/content"
df = pd.read_csv(
    "https://raw.githubusercontent.com/milenaghandilyan/"
    "Airport-Scheduled-Service-Prediction/main/data/airports_cleaned.csv"
)
df.head()
```

3. Run the **Dataset shape** cell and all cells below it in order. Look for `(5500, 8)`. Using **Run all** would also start the web scraper in Part I.

The new model is saved to `/content/airport_service_model.joblib`. Download it from Colab’s Files panel before the runtime ends if you want to keep it.

<details>
<summary>Use the original Google Drive setup</summary>

Create a folder called `Airport_ML_Project` directly inside **My Drive**. Upload only [airports_cleaned.csv](data/airports_cleaned.csv) to it. Run Part II from its first code cell and authorize Drive access when prompted. The last cells save the model in that folder and can overwrite an existing model with the same name.

</details>

<details>
<summary>Collect fresh data with Part I</summary>

Use a fresh project folder or back up existing CSVs first. The sample collection cells write to the same filenames as the full collection. Live records and sampling can change the results.

</details>

<details>
<summary>Predict locally with the saved model</summary>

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

</details>
