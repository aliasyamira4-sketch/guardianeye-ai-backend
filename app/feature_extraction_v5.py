
import pandas as pd
import re
import math
from collections import Counter
from urllib.parse import urlparse
import tldextract


SUSPICIOUS_TLDS = {
    "xyz", "top", "click", "work", "buzz",
    "country", "gq", "tk", "ml", "cf", "ga"
}

SUSPICIOUS_KEYWORDS = {
    "login", "verify", "secure", "account",
    "update", "password", "confirm", "banking"
}

PATH_KEYWORDS = {
    "login", "verify", "secure", "account",
    "password", "signin", "confirm", "payment",
    "update", "wallet", "credential"
}

extractor = tldextract.TLDExtract(
    include_psl_private_domains=True
)


def calculate_entropy(text):
    if not text:
        return 0.0

    counts = Counter(text)
    length = len(text)

    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


def extract_features(url):
    url = str(url).strip()
    parsed_url = urlparse(url)

    hostname = (parsed_url.hostname or "").lower()
    extracted = extractor(hostname)

    domain = extracted.domain
    suffix = extracted.suffix
    subdomain = extracted.subdomain

    has_www = int(hostname.startswith("www."))

    subdomain_parts = [
        part
        for part in subdomain.split(".")
        if part and part != "www"
    ]

    actual_subdomain = ".".join(subdomain_parts)
    subdomain_count = len(subdomain_parts)

    has_ip = int(
        bool(
            re.fullmatch(
                r"(?:\d{1,3}\.){3}\d{1,3}",
                hostname
            )
        )
    )

    domain_entropy = calculate_entropy(domain)
    subdomain_entropy = calculate_entropy(actual_subdomain)
    hostname_entropy = calculate_entropy(hostname)

    path = parsed_url.path.lower()

    path_segments = [
        segment for segment in path.split("/") if segment
    ]

    hostname_keywords = set(hostname.split("."))

    suspicious_keyword = int(
        any(
            keyword in hostname_keywords
            for keyword in SUSPICIOUS_KEYWORDS
        )
    )

    suspicious_path_keyword = int(
        any(
            keyword in path
            for keyword in PATH_KEYWORDS
        )
    )

    hostname_digit_count = sum(
        char.isdigit() for char in hostname
    )

    hostname_letter_count = sum(
        char.isalpha() for char in hostname
    )

    hostname_hyphen_count = hostname.count("-")

    hostname_length = len(hostname)

    hostname_digit_ratio = (
        hostname_digit_count / hostname_length
        if hostname_length > 0 else 0.0
    )

    hostname_letter_ratio = (
        hostname_letter_count / hostname_length
        if hostname_length > 0 else 0.0
    )

    consecutive_digits = int(
        bool(re.search(r"\d{2,}", hostname))
    )

    consecutive_hyphens = int(
        bool(re.search(r"-{2,}", hostname))
    )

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
        "https": int(parsed_url.scheme.lower() == "https"),
        "has_ip": has_ip,
        "subdomain_count": subdomain_count,
        "has_www": has_www,
        "domain_length": len(domain),
        "domain_digit_count": sum(
            char.isdigit() for char in domain
        ),
        "domain_entropy": domain_entropy,
        "tld_length": len(suffix),
        "suspicious_tld": int(suffix in SUSPICIOUS_TLDS),
        "has_suspicious_keyword": suspicious_keyword,
        "subdomain_length": len(actual_subdomain),
        "subdomain_digit_count": sum(
            char.isdigit() for char in actual_subdomain
        ),
        "subdomain_entropy": subdomain_entropy,
        "path_digit_count": sum(
            char.isdigit() for char in path
        ),
        "path_segment_count": len(path_segments),
        "suspicious_path_keyword": suspicious_path_keyword,
        "hostname_entropy": hostname_entropy,
        "hostname_digit_count": hostname_digit_count,
        "hostname_hyphen_count": hostname_hyphen_count,
        "hostname_letter_ratio": hostname_letter_ratio,
        "hostname_digit_ratio": hostname_digit_ratio,
        "consecutive_digits": consecutive_digits,
        "consecutive_hyphens": consecutive_hyphens
    }

    return features


if __name__ == "__main__":
    data = pd.read_csv("dataset/guardianeye_dataset.csv")

    feature_data = data["url"].apply(extract_features)

    features = pd.DataFrame(feature_data.tolist())
    features["label"] = data["label"]

    features.to_csv(
        "dataset/guardianeye_features_v5.csv",
        index=False
    )

    print("Feature Extraction V5 Completed!")
    print("Dataset Shape:", features.shape)

    print("\nLabel Distribution:")
    print(features["label"].value_counts())

    print("\nFeature Columns:")
    print(features.columns.tolist())
