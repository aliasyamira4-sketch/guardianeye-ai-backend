import pandas as pd
import re
from urllib.parse import urlparse


def extract_features(url):
    parsed_url = urlparse(url)

    features = {
        "url_length": len(url),
        "hostname_length": len(parsed_url.netloc),
        "path_length": len(parsed_url.path),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "slash_count": url.count("/"),
        "question_count": url.count("?"),
        "equal_count": url.count("="),
        "at_count": url.count("@"),
        "https": 1 if parsed_url.scheme == "https" else 0,

        "has_ip": 1 if re.search(
            r"https?://(\d{1,3}\.){3}\d{1,3}",
            url
        ) else 0,

        "subdomain_count": max(
            len(parsed_url.netloc.split(".")) - 2,
            0
        ),
    }

    return features


# ==========================================
# Dataset feature extraction
# ==========================================

if __name__ == "__main__":

    # Read GuardianEye dataset
    data = pd.read_csv(
        "dataset/guardianeye_dataset.csv"
    )

    print("=== Dataset Information ===")
    print("Total URLs:", len(data))

    print("\n=== Label Distribution ===")
    print(data["label"].value_counts())

    # Extract URL features
    feature_data = data["url"].apply(
        extract_features
    )

    # Convert features into DataFrame
    features = pd.DataFrame(
        feature_data.tolist()
    )

    # Add label
    features["label"] = data["label"]

    # Save extracted features
    features.to_csv(
        "dataset/guardianeye_features.csv",
        index=False
    )

    print("\n=== Extracted Features ===")
    print(features.head())

    print("\n=== Feature Columns ===")
    print(features.columns.tolist())

    print("\n=== Feature Dataset Shape ===")
    print(features.shape)

    print("\nFeature extraction completed!")
    print(
        "Saved to: dataset/guardianeye_features.csv"
    )