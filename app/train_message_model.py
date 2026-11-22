import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# =========================
# PATH
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent

dataset_file = BASE_DIR / "dataset" / "guardianeye_message_dataset.csv"
model_dir = BASE_DIR / "model"

model_dir.mkdir(exist_ok=True)

vectorizer_file = model_dir / "message_tfidf_vectorizer.pkl"
model_file = model_dir / "message_spam_model.pkl"


# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(dataset_file)

df = df.dropna(subset=["message", "label"])

X = df["message"].astype(str)
y = df["label"]


print("=== GuardianEye Message AI Training ===")
print("Total messages:", len(df))


# =========================
# TRAIN / TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))


# =========================
# TF-IDF
# =========================

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


print("TF-IDF features:", X_train_tfidf.shape[1])


# =========================
# TRAIN MODEL
# =========================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)


# =========================
# EVALUATION
# =========================

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\n=== Model Evaluation ===")
print("Accuracy:", round(accuracy, 4))

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))


# =========================
# SAVE MODEL
# =========================

joblib.dump(vectorizer, vectorizer_file)
joblib.dump(model, model_file)

print("\n=== Model Saved ===")
print("Vectorizer:")
print(vectorizer_file)

print("\nModel:")
print(model_file)

print("\nMessage AI training completed successfully!")