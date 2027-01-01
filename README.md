# Red Wine Quality Classification API

![Tests](https://github.com/omotoyosi-odele/wine-quality-deployment/actions/workflows/tests.yml/badge.svg)

## Overview

An end-to-end binary classification and deployment project using the Cortez et al. (2009) [Red Wine Quality dataset](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009). The model predicts whether a sensory quality rating is at least 7 from 11 physicochemical measurements. A class-balanced RBF support vector machine (SVM), fitted preprocessing pipeline and selected decision threshold are serialized together and served through an authenticated FastAPI endpoint. The application is containerized with Docker and deployed on Google Cloud Run.

## Model evaluation

The original row-wise split allowed identical profiles to appear in both training and testing: **95 of 400 test records** had a matching profile in training. The dataset contains 1,599 records, 240 exact duplicates and 1,359 distinct measurement profiles. Because the dataset does not identify individual wines, identical readings are not necessarily erroneous duplicates.

The revised experiment preserves all records and groups them by the 11 predictor values. A seeded four-fold stratified group split reserves the first fold for testing (1,194 training rows, 405 test rows; 0 overlapping profiles). Five-fold stratified group cross-validation on training rows supplies out-of-fold scores for model and threshold selection by positive-class F1. Stratification is approximate: 12.4% of training records and 17.0% of test records are positive.

![Grouped cross-validation model comparison and held-out confusion matrix](figures/model_evaluation.png)

| Model | Decision threshold | CV precision | CV recall | CV F1 |
|---|---:|---:|---:|---:|
| SVM — default | 0.0 | 0.425 | 0.750 | 0.543 |
| **SVM — selected** | **0.4** | **0.529** | **0.669** | **0.591** |
| Random Forest — default | 0.5 | 0.667 | 0.311 | 0.424 |
| Random Forest — tuned | 0.2 | 0.443 | 0.730 | 0.551 |

These are pooled out-of-fold metrics from the training partition; tuned scores are model-selection estimates. SVM's threshold is a decision-function margin, not a probability. The forest's threshold applies to its estimated positive-class probability.

**Held-out evaluation** (positive class = wine quality ≥ 7):

| Experiment | Test rows (positives) | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Grouped majority-class baseline | 405 (69) | 0.830 | 0.000 | 0.000 | 0.000 |
| **Grouped SVM (selected)** | **405 (69)** | **0.817** | **0.468** | **0.522** | **0.493** |
| Deduplicated sensitivity — SVM | 339 (55) | 0.820 | 0.450 | 0.491 | 0.470 |
| Historical row-split RF (leakage; invalid for generalization) | 400 (54) | 0.9325 | 0.909 | 0.556 | 0.690 |

The deduplicated sensitivity analysis retains the same group assignment, removes exact repeated records and independently repeats model and threshold selection on its training partition. SVM recorded higher training-only cross-validation F1 in both treatments. A separate 24-split review suggested similar held-out performance for SVM and Random Forest; those supplementary runs are not part of the reproducible experiment reported here. The SVM is retained on the stated training-selection criterion, and its serialized artifact is substantially smaller (approximately 59 KB versus 1.8 MB for the former deployed forest). This does not establish consistent superiority on unseen data. The primary model identifies 36 of 69 positive test records (33 missed and 41 false positives); its average precision is 0.505. Although the majority baseline has higher accuracy, it detects no positive wines. These results motivate the model choice, but do not establish production-grade classification performance. The historical result is included only to document why the evaluation was corrected; the differing split and selected model mean the change in F1 is not a controlled estimate of leakage's causal effect alone.

**Limitations:** This is retrospective internal evaluation on one previously explored dataset, not external validation. Groups protect against exact input-profile overlap but cannot identify unknown wine batches or producers. Neither misclassification cost has been quantified, so F1 is the selection metric; a different operational objective could justify a different threshold.

Run `python train_model.py` to reproduce the evaluation and regenerate the model artifact and `evaluation_results.json`. The training notebook uses the same script.

## Cloud Run deployment

The revised SVM model was built from the Dockerfile, deployed to Cloud Run as revision `wine-api-service-00005-hep`, and smoke-tested with an authenticated prediction (HTTP 200) before receiving 100% of service traffic.

**Base URL:** https://wine-api-service-jq3qealboa-uc.a.run.app

**Interactive Docs (Swagger UI):** [Click here to test the API](https://wine-api-service-jq3qealboa-uc.a.run.app/docs)

**API Key:** available on request

**Method:** `POST`



## Repository Structure

* `wine_quality_train_model.ipynb`: Reproducible notebook for the data audit, training-only EDA, model selection and evaluation.
* `wine_quality_pipeline.pkl`: Serialized scikit-learn `FixedThresholdClassifier` wrapping the fitted `StandardScaler`–`SVC` pipeline (decision threshold 0.4).
* `train_model.py`: Duplicate-safe training, evaluation, threshold selection and model export.
* `evaluation_results.json`: Machine-readable metrics, split details and training environment.
* `figures/model_evaluation.png`: Model comparison and held-out confusion matrix.
* `main.py`: The FastAPI application code that loads the model, validates incoming JSON data using Pydantic, and serves predictions.
* `Dockerfile`: The configuration file used to build the isolated Python 3.11 container for the application.
* `requirements.txt`: The specific Python dependencies required to run the API.
* `tests/test_main.py`: API tests for authentication, predictions and input validation.
* `tests/test_training.py`: Regression tests for group separation and the exported model.

## Local Setup & Development

### 1. Standard Python Environment

To run the API directly on your local machine without Docker:

```bash
# Clone the repository and navigate into it
git clone https://github.com/omotoyosi-odele/wine-quality-deployment.git
cd wine-quality-deployment

# Create and activate a virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the FastAPI server
export API_KEY=choose-any-key
uvicorn main:app --reload --port 8080

```

Once running, you can access the interactive API documentation and test the endpoint directly in your browser at: `http://localhost:8080/docs`

### 2. Docker Container Setup

To build and run the application using Docker:

```bash
# Build the Docker image
docker build -t wine-api .

# Run the container locally
docker run -p 8080:8080 -e API_KEY=choose-any-key wine-api

```

### 3. Reproducing training and running the tests

The test suite checks API key authentication, input validation, valid predictions, disjoint feature groups in training/test and CV folds, and consistency between the saved model and evaluation metadata. CI runs the tests on Python 3.11. To reproduce the model before testing:

```bash
pip install -r requirements.txt -r requirements-dev.txt
python train_model.py
pytest -v
```

For the notebook and its charts, install `requirements-notebook.txt` as well.

## Testing the API

Test the model locally using `curl` after starting the API, or use the deployed Cloud Run base URL above.

```bash
curl -X 'POST' \
  'http://localhost:8080/predict' \
  -H 'accept: application/json' \
  -H "X-API-Key: $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
  "fixed_acidity": 7.4,
  "volatile_acidity": 0.7,
  "citric_acid": 0.0,
  "residual_sugar": 1.9,
  "chlorides": 0.076,
  "free_sulfur_dioxide": 11.0,
  "total_sulfur_dioxide": 34.0,
  "density": 0.9978,
  "pH": 3.51,
  "sulphates": 0.56,
  "alcohol": 9.4
}'

```

**Expected Response:**

```json
{
  "prediction": 0,
  "interpretation": "Bad Quality"
}

```
### Testing via Swagger UI (Interactive Docs)
FastAPI automatically generates an interactive graphical interface to test the API directly from your browser. 

1. **Access the UI:** Open `http://localhost:8080/docs` (or the live Cloud Run docs URL above).
2. **Authenticate:** Click the **Authorize** button at the top right of the page.
   * Enter your API key
   * Click **Authorize**, then click **Close**.
3. **Send a Request:**
   * Click on the green **`POST /predict`** box to expand it.
   * Click the **Try it out** button.
   * Paste the following sample data into the **Request body** box:
     ```json
     {
       "fixed_acidity": 7.4,
       "volatile_acidity": 0.7,
       "citric_acid": 0.0,
       "residual_sugar": 1.9,
       "chlorides": 0.076,
       "free_sulfur_dioxide": 11.0,
       "total_sulfur_dioxide": 34.0,
       "density": 0.9978,
       "pH": 3.51,
       "sulphates": 0.56,
       "alcohol": 9.4
     }
     ```
   * Click the blue **Execute** button.
4. **View Results:** Scroll down to the **Server response** section to see the output

```json
{
  "prediction": 0,
  "interpretation": "Bad Quality"
}

```

![Live Swagger UI with the sample prediction request filled in, before authorization and execution](figures/swagger-live.jpg)

*Current deployed API, with an example request prepared. The authenticated HTTP 200 smoke test was performed separately; no API key is shown.*

## Deployment Architecture

This application follows a strict backend-only architecture:

1. **Client:** Sends a POST request with JSON payload and API Key.
2. **Google Cloud Run:** Serverless compute automatically routes the request and scales containers as needed.
3. **FastAPI (Docker):** Receives the request on port 8080, authenticates the key, maps the data schema, and passes it to the ML pipeline.
4. **Scikit-Learn Pipeline:** Scales the incoming numeric features and applies the trained SVM and its serialized decision threshold (0.4).

---
