# Breast Cancer Classification using Machine Learning

## 1. Project Overview

This project uses machine learning to classify breast cancer tumours as **Malignant** or **Benign** using numerical features from the Wisconsin Breast Cancer dataset.

The project compares multiple machine learning models, evaluates their performance using cross-validation and a separate test dataset, and saves the best-performing model for future predictions.

**Important:** This project is for educational purposes only. It is not a clinically validated diagnostic system.

## 2. Dataset Information

- **Dataset:** Wisconsin Breast Cancer Dataset
- **Source:** `sklearn.datasets.load_breast_cancer()`
- **Total samples:** 569
- **Numerical features:** 30
- **Classes:** 2

### Target labels

| Label | Diagnosis |
|---|---|
| 0 | Malignant |
| 1 | Benign |

### Class distribution

- Benign: 357 samples (62.7%)
- Malignant: 212 samples (37.3%)

The dataset contains no missing values or duplicate rows.

## 3. Technologies and Libraries

- Python 3.10+
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## 4. Project Structure

```text
Eq/
│
├── train.py
├── predict.py
├── README.md
├── requirements.txt
├── example_input.txt
│
├── models/
│   └── model.joblib
│
└── outputs/
    ├── class_distribution.png
    ├── correlation_heatmap.png
    ├── confusion_matrix.png
    ├── model_comparison.csv
    └── metrics.json
```

## 5. Installation and Setup

### Step 1: Clone or download the project

Open the project folder in VS Code.

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

## 6. Model Training

Run the following command:

```bash
python train.py
```

The training script performs:

1. Dataset loading and exploration.
2. Missing-value and duplicate checks.
3. Class distribution visualization.
4. Correlation analysis.
5. Stratified 80:20 train-test split.
6. Feature scaling where required.
7. Model training and 5-fold stratified cross-validation.
8. Model comparison and selection.
9. Final evaluation on the test dataset.
10. Saving the trained model using Joblib.

The trained model is saved at:

```text
models/model.joblib
```

Evaluation results and visualizations are saved in the `outputs/` folder.

## 7. Model Comparison

Three models were evaluated:

- Dummy Classifier (baseline)
- Logistic Regression
- Random Forest Classifier

### Cross-validation results

The following results are the mean scores from 5-fold stratified cross-validation on the training data.

| Model | Mean Accuracy | Malignant Recall | Malignant F1 |
|---|---:|---:|---:|
| Dummy Classifier | 0.6264 | 0.0000 | 0.0000 |
| Logistic Regression | 0.9758 | 0.9765 | 0.9681 |
| Random Forest | 0.9604 | 0.9706 | 0.9484 |

### Selected model

**Logistic Regression** was selected because it achieved the highest mean cross-validation accuracy and strong malignant recall, precision, and F1-score.

A StandardScaler was included in its Pipeline so that scaling is fitted separately within each cross-validation fold.

## 8. Final Test Results

The selected Logistic Regression pipeline was evaluated on the separate held-out test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 95.61% |
| Malignant Precision | 91.11% |
| Malignant Recall | 97.62% |
| Malignant F1-score

## Key Features

- Automated data exploration and visualization.
- Comparison of multiple machine learning classifiers.
- Stratified cross-validation for reliable model evaluation.
- Saved machine learning pipeline for reuse.
- Prediction script with input validation.
- Reproducible training and evaluation workflow.