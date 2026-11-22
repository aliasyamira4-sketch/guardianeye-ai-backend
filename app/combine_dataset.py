import pandas as pd
from pathlib import Path

# ==============================
# File paths
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent

phishing_file = BASE_DIR / "dataset" / "phishing_urls.csv"
legitimate_file = BASE_DIR / "dataset" / "legitimate_urls.csv"

output_file = BASE_DIR / "dataset" / "guardianeye_dataset.csv"


# ==============================
# Read datasets
# ==============================

print("Reading phishing dataset...")
phishing_df = pd.read_csv(phishing_file)

print("Reading legitimate dataset...")
legitimate_df = pd.read_csv(legitimate_file)


# ==============================
# Combine datasets
# ==============================

combined_df = pd.concat(
    [legitimate_df, phishing_df],
    ignore_index=True
)


# ==============================
# Remove duplicates
# ==============================

combined_df = combined_df.drop_duplicates(
    subset=["url"]
)


# ==============================
# Shuffle dataset
# ==============================

combined_df = combined_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ==============================
# Save combined dataset
# ==============================

combined_df.to_csv(
    output_file,
    index=False
)


# ==============================
# Display information
# ==============================

print()
print("GuardianEye dataset created!")
print("Total URLs:", len(combined_df))

print()
print("Label distribution:")
print(combined_df["label"].value_counts())

print()
print("Output file:")
print(output_file)