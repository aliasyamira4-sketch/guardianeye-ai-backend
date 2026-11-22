import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_file = BASE_DIR / "dataset" / "raw" / "sms_spam_collection" / "SMSSpamCollection"
output_file = BASE_DIR / "dataset" / "message_dataset.csv"

# Read SMS Spam Collection
df = pd.read_csv(
    input_file,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

# Convert labels
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Remove missing values
df = df.dropna(subset=["message", "label"])

# Remove duplicate messages
df = df.drop_duplicates(subset=["message"])

# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save processed dataset
df.to_csv(output_file, index=False)

print("=== GuardianEye Message Dataset ===")
print("Total messages:", len(df))

print("\n=== Label Distribution ===")
print(df["label"].value_counts())

print("\n=== First 5 Messages ===")
print(df.head())

print("\nDataset saved to:")
print(output_file)