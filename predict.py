import sys
import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer


print("Loading Breast Cancer Prediction Model...")
try:
    model = joblib.load("models/model.joblib")
except FileNotFoundError:
    print("ERROR: Model file not found. Run train.py first.")
    sys.exit(1)

cancer = load_breast_cancer()
feature_names = cancer.feature_names

EXPECTED_FEATURES = 30

values = sys.argv[1:]

if len(values) != EXPECTED_FEATURES:
    print(f"ERROR: Exactly {EXPECTED_FEATURES} values required.")
    print(f"Received: {len(values)} values.")
    sys.exit(1)

try:
    values = [float(value) for value in values]
except ValueError:
    print("ERROR: All inputs must be numerical.")
    sys.exit(1)

if not np.all(np.isfinite(values)):
    print("ERROR: Missing or invalid numerical values.")
    sys.exit(1)


input_data = np.array(values).reshape(1, -1)

prediction = model.predict(input_data)[0]
probabilities = model.predict_proba(input_data)[0]


print("\n========== PREDICTION RESULT ==========")

if prediction == 0:
    print("Predicted Diagnosis: MALIGNANT")
else:
    print("Predicted Diagnosis: BENIGN")

print("\nPrediction Probabilities:")

for label, probability in zip(model.classes_, probabilities):
    diagnosis = "Malignant" if label == 0 else "Benign"
    print(f"{diagnosis}: {probability * 100:.2f}%")

print("\nPrediction completed successfully.")

print("Note: Educational use only. Not for clinical diagnosis.")
