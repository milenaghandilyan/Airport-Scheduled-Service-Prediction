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

## Running the project

1. Upload the notebook to [Google Colab](https://colab.research.google.com/). The Python packages are listed in `requirements.txt`. Colab supplies Google Drive integration.
2. Use a fresh Drive folder at `MyDrive/Airport_ML_Project` for a new collection. Back up existing CSVs first. The initial sample cells write to the same filenames as the full collection.
3. Follow Part I to collect and clean the records. Check the collection progress before starting Part II. Live records and random sampling can change the results.
4. If you already have `airports_cleaned.csv`, put it in that Drive folder and start at Part II. The last cells save and reload `airport_service_model.joblib` and check its predictions.

The notebook includes saved outputs. The original CSV files and trained model are separate Drive files and are not bundled here.
