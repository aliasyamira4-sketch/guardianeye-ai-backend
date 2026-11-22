import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# =========================
# LOAD FEATURE DATASET
# =========================

data = pd.read_csv(
    "dataset/guardianeye_features.csv"
)

print("=== Dataset Loaded ===")
print(f"Total samples: {len(data)}")


# =========================
# DISPLAY LABEL DISTRIBUTION
# =========================

print("\n=== Label Distribution ===")
print(data["label"].value_counts())


# =========================
# SEPARATE FEATURES AND LABEL
# =========================

X = data.drop(columns=["label"])
y = data["label"]


# =========================
# SPLIT DATA
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


print("\n=== Training Information ===")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# =========================
# CREATE RANDOM FOREST
# =========================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


# =========================
# TRAIN MODEL
# =========================

print("\n=== Training Model ===")

model.fit(X_train, y_train)

print("Model training completed.")


# =========================
# TEST MODEL
# =========================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)


# =========================
# MODEL EVALUATION
# =========================

print("\n=== Model Evaluation ===")
print(f"Accuracy: {accuracy:.4f}")

print("\n=== Classification Report ===")
print(
    classification_report(
        y_test,
        predictions
    )
)


# =========================
# SAVE MODEL
# =========================

model_path = "model/phishing_url_model.pkl"

joblib.dump(
    model,
    model_path
)

print("\n=== Model Saved ===")
print(f"Model location: {model_path}")