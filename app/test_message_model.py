import joblib
from pathlib import Path


# =========================
# PATH
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent

model_file = BASE_DIR / "model" / "message_spam_model.pkl"
vectorizer_file = BASE_DIR / "model" / "message_tfidf_vectorizer.pkl"


# =========================
# LOAD MODEL
# =========================

model = joblib.load(model_file)
vectorizer = joblib.load(vectorizer_file)


# =========================
# TEST MESSAGES
# =========================

test_messages = [
    "Hi, are you coming to class tomorrow?",
    "Congratulations! You have won RM5000. Click here to claim your prize.",
    "URGENT! Your account has been suspended. Verify your password immediately.",
    "Hey, don't forget our meeting at 3 PM.",
    "You have won a FREE gift! Click here now to claim your reward."
]


# =========================
# PREDICTION
# =========================

print("=== GuardianEye Message AI Test ===")

for message in test_messages:

    message_tfidf = vectorizer.transform([message])

    probability = model.predict_proba(message_tfidf)[0]

    safe_probability = probability[0]
    spam_probability = probability[1]

    # =========================
    # 3-LEVEL DETECTION
    # =========================

    if spam_probability >= 0.70:
        result = "Potential Scam Message"

    elif spam_probability >= 0.30:
        result = "Suspicious Message"

    else:
        result = "Safe Message"

    # =========================
    # SAFETY SCORE
    # =========================

    safety_score = round(safe_probability * 100)

    print("\nMessage:")
    print(message)

    print("Result:", result)
    print("Spam Probability:", round(spam_probability, 2))
    print("Safe Probability:", round(safe_probability, 2))
    print("Safety Score:", safety_score, "/ 100")