# Predicting Scheduled Airline Service Availability

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/milenaghandilyan/Airport-Scheduled-Service-Prediction/blob/main/Airport_Service_Prediction.ipynb)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E)
![Task](https://img.shields.io/badge/Binary_classification-006D77)

**Milena Ghandilyan and Arpi Dodoyan** · Algorithms and Programming Systems

Supervisors · **Varazdat Avetisyan** and **Varuzhan Baghdasaryan**

Can we tell whether an airport has scheduled airline service from its location, elevation and facility type? We trained four classifiers on data collected from OurAirports and compared them with a baseline that always predicts no service.

> Our logistic regression model identified **39 of 48 airports with scheduled service** in the test set. It also flagged 39 airports without service. That gives us **81.25% recall** and **50% precision**.

[Notebook](Airport_Service_Prediction.ipynb) · [Data collection](#data-collection) · [Model selection](#model-selection) · [Test results](#test-results) · [All 24 charts](images/) · [Repository structure](#repository-structure) · [How to run](#how-to-run)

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

```text
├── Airport_Service_Prediction.ipynb   # Web scraping → cleaning → EDA → modeling → evaluation
├── data/                              # Airport links, 6,496 raw records and 5,500 cleaned records
├── images/                            # 24 charts and a figure index
├── models/                            # Trained logistic regression pipeline (.joblib)
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Files and folders excluded from version control
└── README.md                          # Project overview, results and instructions
```

## How to run

**Use the saved model locally** to make predictions without scraping or retraining. You can skip these local setup steps if you only want to [retrain in Colab](#retrain-in-colab).

### 1. Get the code

Open a terminal and run both commands to download the project and enter its folder.

```bash
git clone https://github.com/milenaghandilyan/Airport-Scheduled-Service-Prediction.git
cd Airport-Scheduled-Service-Prediction
```

**Without Git**, select **Code → Download ZIP** on GitHub. Extract the ZIP and open the folder containing `requirements.txt`, `data/` and `models/`. On Windows, right-click an empty area inside that folder and choose **Open in Terminal**.

### 2. Install the dependencies

Run this command in the same terminal.

```bash
python -m pip install -r requirements.txt scikit-learn==1.6.1
```

### 3. Make predictions

Type `python` in the same terminal and press Enter. When you see `>>>`, paste the example below and press Enter. Only load Joblib files you trust.

```python
import joblib
import pandas as pd

model = joblib.load("models/airport_service_model.joblib")
airports = pd.read_csv("data/airports_cleaned.csv", nrows=5)
features = ["latitude", "longitude", "elevation_ft", "country", "facility_type"]
print(model.predict(airports[features]))
```

Each prediction is `1` for scheduled service or `0` for no scheduled service.

### Retrain in Colab

**To retrain in [Google Colab](https://colab.research.google.com/github/milenaghandilyan/Airport-Scheduled-Service-Prediction/blob/main/Airport_Service_Prediction.ipynb)**, start with Part II using one of the options below. **Run all** starts the scraper in Part I.

<details>
<summary>Train directly from GitHub without Drive</summary>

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

3. Run the **Dataset shape** cell and all cells below it in order. Look for `(5500, 8)`.

The new model is saved to `/content/airport_service_model.joblib`. Download it from Colab’s Files panel before the runtime ends if you want to keep it.

</details>

<details>
<summary>Use the original Google Drive setup</summary>

Create a folder called `Airport_ML_Project` directly inside **My Drive**. Upload only [airports_cleaned.csv](data/airports_cleaned.csv) to it. Run Part II from its first code cell and authorize Drive access when prompted. The last cells save the model in that folder and can overwrite an existing model with the same name.

</details>

<details>
<summary>Collect fresh data with Part I</summary>

Use a fresh project folder or back up existing CSVs first. The sample collection cells write to the same filenames as the full collection. Live records and sampling can change the results.

</details>
