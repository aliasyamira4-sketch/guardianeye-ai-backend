import joblib
import pandas as pd

from feature_extraction import extract_features


# ==============================
# Load trained model
# ==============================

model = joblib.load(
    "model/phishing_url_model.pkl"
)

print("=== GuardianEye AI URL Test ===")


# ==============================
# Test URLs
# ==============================

test_urls = [
    "https://google.com/",
    "https://github.com/",
    "https://www.youtube.com/",
    "https://example.com/login/verify-account",
    "http://192.168.1.100/login/verify",
    "https://example.com/free-gift-winner/claim",
]


# ==============================
# Test each URL
# ==============================

for url in test_urls:

    features = extract_features(url)

    input_data = pd.DataFrame([features])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        result = "Potential Phishing"
    else:
        result = "Safe"

    print("\n--------------------------------")
    print(f"URL: {url}")
    print(f"Prediction: {result}")
    print(
        f"Phishing Probability: {probability[1]:.2f}"
    )
    print(
        f"Safe Probability: {probability[0]:.2f}"
    )