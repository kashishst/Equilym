import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, recall_score, precision_score, f1_score

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
import joblib
import json

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

cancer = load_breast_cancer()

df = pd.DataFrame(
    cancer.data,
    columns=cancer.feature_names
)

df["target"] = cancer.target

df["diagnosis"] = df["target"].map({
    0: "Malignant",
    1: "Benign"
})

print("\n========== FIRST 10 ROWS ==========")
print(df.head(10).to_string())


print("\n========== DATASET DIMENSIONS ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


print("\n========== SUMMARY STATISTICS ==========")
print(df.describe().to_string())


print("\n========== TARGET LABELS ==========")
print("0 = Malignant")
print("1 = Benign")

print("\nClass Counts:")
print(df["diagnosis"].value_counts())


print("\n========== MISSING VALUES ==========")
print(df.isnull().sum().to_string())

print("\nTotal Missing Values:", df.isnull().sum().sum())


print("\n========== DUPLICATE ROWS ==========")

duplicates = df.duplicated().sum()

print("Number of duplicate rows:", duplicates)

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="diagnosis",
    hue="diagnosis",
    order=["Malignant", "Benign"],
    palette=["#e74c3c", "#2ecc71"],
    legend=False
)

plt.title("Distribution of Malignant and Benign Cases")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Samples")
plt.tight_layout()

plt.savefig("outputs/class_distribution.png", dpi=300)
plt.show()


correlation_data = df.drop(columns=["diagnosis"])

correlation_matrix = correlation_data.corr()

plt.figure(figsize=(20, 16))

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    center=0,
    linewidths=0.1
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig("outputs/correlation_heatmap.png", dpi=300)
plt.show()

target_correlation = (
    correlation_matrix["target"]
    .drop("target")
    .abs()
    .sort_values(ascending=False)
)

top_five_features = target_correlation.head(5)

print("\n========== FIVE INFORMATIVE FEATURES ==========")

for feature, correlation in top_five_features.items():
    print(f"{feature}: {correlation:.4f}")


print("\n========== DATA OBSERVATIONS ==========")

benign_count = (df["target"] == 1).sum()
malignant_count = (df["target"] == 0).sum()

print(
    f"Observation 1: The dataset contains {benign_count} "
    f"benign samples and {malignant_count} malignant samples. "
    "Therefore, benign cases are more frequent."
)

print(
    "Observation 2: Features such as worst radius, "
    "worst perimeter and worst concave points show strong "
    "relationships with the diagnosis target. This suggests "
    "that tumour size and boundary characteristics are "
    "useful for classification."
)

print("\nVisualizations saved successfully in outputs folder.")


X = df[cancer.feature_names]

y = df["target"]

print("\n========== FEATURE AND TARGET SHAPES ==========")
print("Features shape:", X.shape)
print("Target shape:", y.shape)



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN-TEST SPLIT ==========")

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())


print("\n========== CLASS PROPORTIONS ==========")

print("Original dataset:")
print(y.value_counts(normalize=True).sort_index())

print("\nTraining dataset:")
print(y_train.value_counts(normalize=True).sort_index())

print("\nTesting dataset:")
print(y_test.value_counts(normalize=True).sort_index())

print("\nTrain-test split completed successfully.")



cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

malignant_recall = make_scorer(recall_score, pos_label=0)
malignant_precision = make_scorer(precision_score, pos_label=0)
malignant_f1 = make_scorer(f1_score, pos_label=0)

scoring = {
    "accuracy": "accuracy",
    "malignant_recall": malignant_recall,
    "malignant_precision": malignant_precision,
    "malignant_f1": malignant_f1
}


models = {
    "Dummy Classifier": Pipeline([
        ("classifier", DummyClassifier(strategy="most_frequent"))
    ]),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42
        ))
    ])
}


cv_results = []

print("\n========== 5-FOLD CROSS-VALIDATION ==========")

for model_name, model in models.items():

    print(f"\nTraining: {model_name}")

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    result = {
        "Model": model_name,
        "Accuracy Mean": scores["test_accuracy"].mean(),
        "Accuracy Std": scores["test_accuracy"].std(),
        "Malignant Recall Mean": scores["test_malignant_recall"].mean(),
        "Malignant Precision Mean": scores["test_malignant_precision"].mean(),
        "Malignant F1 Mean": scores["test_malignant_f1"].mean()
    }

    cv_results.append(result)

    print(f"Mean Accuracy: {result['Accuracy Mean']:.4f}")
    print(f"Accuracy Std: {result['Accuracy Std']:.4f}")
    print(f"Malignant Recall: {result['Malignant Recall Mean']:.4f}")
    print(f"Malignant Precision: {result['Malignant Precision Mean']:.4f}")
    print(f"Malignant F1: {result['Malignant F1 Mean']:.4f}")



cv_results_df = pd.DataFrame(cv_results)

cv_results_df = cv_results_df.sort_values(
    by="Malignant Recall Mean",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(cv_results_df.to_string(index=False))

cv_results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nCross-validation results saved successfully.")





final_model = models["Logistic Regression"]

final_model.fit(X_train, y_train)


y_pred = final_model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, pos_label=0
)

recall = recall_score(
    y_test, y_pred, pos_label=0
)

f1 = f1_score(
    y_test, y_pred, pos_label=0
)

print("\n========== FINAL TEST RESULTS ==========")

print(f"Accuracy: {accuracy:.4f}")
print(f"Malignant Precision: {precision:.4f}")
print(f"Malignant Recall: {recall:.4f}")
print(f"Malignant F1 Score: {f1:.4f}")



cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Malignant", "Benign"]
)

disp.plot(cmap="Blues", values_format="d")

plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=300
)

plt.show()




true_malignant_detected = cm[0, 0]

false_negatives = cm[0, 1]

malignant_total = cm[0, :].sum()

malignant_recall = (
    true_malignant_detected / malignant_total
)

print("\n========== MALIGNANT CASE ANALYSIS ==========")

print("Actual malignant cases:", malignant_total)

print("Malignant cases correctly detected:",
      true_malignant_detected)

print("Malignant cases predicted as benign:",
      false_negatives)

print(f"Malignant Recall: {malignant_recall:.4f}")



print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Malignant", "Benign"],
        zero_division=0
    )
)




metrics = {
    "model": "Logistic Regression",
    "test_accuracy": float(accuracy),
    "malignant_precision": float(precision),
    "malignant_recall": float(recall),
    "malignant_f1": float(f1),
    "malignant_false_negatives": int(false_negatives)
}

with open("outputs/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)


print("\nEvaluation completed successfully.")



joblib.dump(
    final_model,
    "models/model.joblib"
)

print("\nModel saved successfully!")
print("Location: models/model.joblib")
