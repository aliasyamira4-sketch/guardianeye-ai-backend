import pandas as pd
from pathlib import Path

# ==============================
# File paths
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent

tranco_file = (
    BASE_DIR
    / "dataset"
    / "raw"
    / "tranco_94GG2-1m.csv"
    / "top-1m.csv"
)

output_file = BASE_DIR / "dataset" / "legitimate_urls.csv"


# ==============================
# Read Tranco dataset
# ==============================

print("Reading Tranco dataset...")

df = pd.read_csv(
    tranco_file,
    header=None,
    names=["rank", "domain"]
)

print("Total Tranco domains:", len(df))


# ==============================
# Remove missing domains
# ==============================

df = df.dropna(subset=["domain"])


# ==============================
# Remove duplicate domains
# ==============================

df = df.drop_duplicates(subset=["domain"])


# ==============================
# Take first 20,000 domains
# ==============================

df = df.head(20000)


# ==============================
# Create HTTPS URLs
# ==============================

df["url"] = "https://" + df["domain"].astype(str) + "/"


# ==============================
# Label
# 0 = legitimate training example
# ==============================

df["label"] = 0


# ==============================
# Keep required columns
# ==============================

df = df[["url", "label"]]


# ==============================
# Save dataset
# ==============================

df.to_csv(output_file, index=False)

print()
print("Legitimate dataset created!")
print("Number of legitimate URLs:", len(df))
print("Output file:", output_file)