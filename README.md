# AI-Powered Fraud Detection System Using NumPy

An end-to-end machine learning project that detects potentially fraudulent financial transactions using **Logistic Regression implemented from scratch with Python and NumPy**.

The project demonstrates the complete AI/ML workflow, including data loading, preprocessing, feature engineering, model training, evaluation, model saving, and prediction.

---

## Project Overview

Financial fraud detection is an important application of machine learning. Traditional rule-based systems often struggle to identify suspicious transaction patterns.

This project uses transaction-related features to estimate the probability that a transaction is fraudulent.

The Logistic Regression algorithm is implemented using NumPy without Scikit-learn, providing a practical understanding of the mathematical foundations behind machine learning.

### Key Features

- Load and process transaction datasets using NumPy.
- Perform train-test splitting.
- Handle missing values using median imputation.
- Standardize numerical features.
- Perform feature engineering.
- Implement Logistic Regression from scratch.
- Optimize model parameters using Gradient Descent.
- Calculate fraud probabilities using the Sigmoid function.
- Evaluate the model using classification metrics.
- Compare different classification thresholds.
- Save and load trained model parameters.
- Predict fraudulent transactions using new input data.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computing and ML implementation |
| Matplotlib | Data visualization dependency |
| Logistic Regression | Classification algorithm |
| Gradient Descent | Model optimization |
| VS Code | Development environment |
| Git and GitHub | Version control |

---

## Dataset Description

**Dataset:** `ai_engineering_fraud_transactions.csv`

The dataset contains 1,000 transaction records with 15 columns, including a transaction ID and 14 numerical attributes.

The transaction ID is excluded from model training.

### Input Features

| Feature | Description |
|---|---|
| Customer Age | Age of the customer |
| Account Age Days | Number of days the account has existed |
| Transaction Amount | Amount involved in the transaction |
| Average Spending 30D | Average spending over 30 days |
| Transaction Count 7D | Number of transactions in the last 7 days |
| Distance From Home | Distance of transaction from the customer's home |
| Merchant Risk Score | Risk score associated with the merchant |
| Device Trust Score | Trust score of the transaction device |
| Transaction Hour | Hour at which the transaction occurred |
| Is Weekend | Whether the transaction occurred on a weekend |
| Is International | Whether the transaction was international |
| Failed Attempts 24H | Number of failed attempts in 24 hours |
| Credit Utilization | Percentage of credit utilization |

### Target Variable

`fraud_label`

- `0` – Legitimate transaction
- `1` – Fraudulent transaction

The model uses 13 original input features and creates 2 additional engineered features, resulting in 15 features.

---

## Project Architecture

```text
fraud_detection_project/
│
├── data/
│   └── ai_engineering_fraud_transactions.csv
│
├── models/
│   └── fraud_model.npz
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model.py
│   ├── evaluation.py
│   └── prediction.py
│
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

### Module Description

| File | Responsibility |
|---|---|
| `data_loader.py` | Loads the dataset and separates features and labels |
| `preprocessing.py` | Performs data splitting, missing-value handling and standardization |
| `feature_engineering.py` | Creates additional transaction-related features |
| `model.py` | Implements Logistic Regression and Gradient Descent |
| `evaluation.py` | Calculates model evaluation metrics |
| `prediction.py` | Loads the saved model and predicts new transactions |
| `train.py` | Executes the complete training pipeline |
| `predict.py` | Demonstrates predictions using the trained model |

---

## Machine Learning Workflow

The project follows these steps:

### 1. Data Loading

Load the transaction dataset using NumPy and separate the input features from the target labels.

### 2. Data Preprocessing

- Shuffle the dataset.
- Split the dataset into 80% training and 20% testing data.
- Handle missing values using median imputation.
- Standardize the numerical features.

Training-set statistics are reused for the test set to prevent data leakage.

### 3. Feature Engineering

Two additional features are created:

**Spending Ratio**

Compares the transaction amount with the customer's average spending.

```python
spending_ratio = transaction_amount / average_spending
```

**High Merchant Risk Indicator**

Identifies transactions involving merchants with a risk score above 0.7.

```python
high_risk = (merchant_risk > 0.7).astype(float)
```

### 4. Model Training

Logistic Regression is implemented from scratch using NumPy.

The implementation includes:

- Weight and bias initialization.
- Forward propagation.
- Sigmoid activation.
- Binary Cross-Entropy loss.
- Gradient calculation.
- Gradient Descent optimization.

The model learns patterns from the training dataset and calculates the probability of fraud.

### 5. Model Evaluation

The trained model is evaluated using:

- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1-score

The project also compares classification thresholds of 0.3, 0.5 and 0.7.

### 6. Model Saving

The trained weights, bias, and preprocessing parameters are saved using NumPy's `.npz` format.

### 7. Prediction

The saved model is loaded to predict the fraud probability of new transactions.

---

## Installation and Setup

### Prerequisites

- Python 3.10 or above
- VS Code
- Git

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### Step 2: Navigate to the Project

```bash
cd fraud_detection_project
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Add the Dataset

Place the dataset inside the `data/` directory:

```text
data/ai_engineering_fraud_transactions.csv
```

---

## Running the Project

### Train the Model

Execute:

```bash
python train.py
```

This runs the complete training pipeline and saves the trained model inside the `models/` directory.

### Predict New Transactions

After successful model training, execute:

```bash
python predict.py
```

This loads the saved model and displays:

- Transaction number
- Predicted fraud probability
- Predicted class
- Actual class for demonstration and comparison

---

## Model Evaluation

The educational baseline implementation produced approximately the following results:

| Metric | Result |
|---|---:|
| Accuracy | 56% |
| Precision | 60% |
| Recall | 43.69% |
| F1-score | 50.56% |

### Threshold Comparison

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.3 | 54.14% | 95.15% | 69.01% |
| 0.5 | 60.00% | 43.69% | 50.56% |
| 0.7 | 100.00% | 5.83% | 11.01% |

The results illustrate how changing the classification threshold affects fraud detection.

A lower threshold identifies more potentially fraudulent transactions but can also increase false positives.

**Note:** These are preliminary educational results, not production-grade performance. Further model validation, feature improvements, and hyperparameter tuning are necessary.

---

## Key Concepts Demonstrated

This project provides hands-on experience with:

- NumPy arrays and vectorized operations.
- Data preprocessing and cleaning.
- Statistical operations.
- Boolean indexing and filtering.
- Broadcasting.
- Feature engineering.
- Matrix multiplication.
- Logistic Regression.
- Sigmoid activation.
- Binary Cross-Entropy.
- Gradient Descent.
- Confusion Matrix.
- Precision, Recall and F1-score.
- Model persistence and inference.

---

## Future Improvements

Potential enhancements include:

- Exploratory Data Analysis and visualizations.
- Feature selection and feature importance analysis.
- Hyperparameter optimization.
- Cross-validation.
- Handling class imbalance.
- Comparing Logistic Regression with other ML algorithms.
- Building a FastAPI prediction service.
- Developing a web-based fraud monitoring dashboard.
- Deploying the model as an API.

---

## Learning Objective

The primary objective of this project is to understand the complete machine learning lifecycle by implementing the core mathematical operations using NumPy rather than relying entirely on prebuilt machine learning libraries.

It demonstrates how raw transaction data can be transformed into a trained classification model capable of predicting potentially fraudulent transactions.

---
