import pandas as pd
from pathlib import Path

# ==============================
# File paths
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent

phish_file = BASE_DIR / "dataset" / "raw" / "online-valid.csv"
output_file = BASE_DIR / "dataset" / "phishing_urls.csv"


# ==============================
# Read PhishTank dataset
# ==============================

print("Reading PhishTank dataset...")

df = pd.read_csv(phish_file)

print("Total PhishTank records:", len(df))


# ==============================
# Select verified and online URLs
# ==============================

df = df[
    (df["verified"] == "yes") &
    (df["online"] == "yes")
].copy()

print("Verified + online phishing URLs:", len(df))


# ==============================
# Select required columns
# ==============================

df = df[["url"]]

# Label:
# 1 = Phishing
df["label"] = 1


# ==============================
# Remove missing URLs
# ==============================

df = df.dropna(subset=["url"])

# Remove duplicate URLs
df = df.drop_duplicates(subset=["url"])


# ==============================
# Limit dataset size
# ==============================

# We will start with 20,000 phishing URLs
df = df.head(20000)


# ==============================
# Save dataset
# ==============================

df.to_csv(output_file, index=False)

print()
print("Dataset preparation completed!")
print("Phishing URLs saved:", len(df))
print("Output file:", output_file)