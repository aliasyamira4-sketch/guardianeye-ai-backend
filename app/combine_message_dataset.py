import pandas as pd
from pathlib import Path


# =========================
# PATH
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent

original_file = BASE_DIR / "dataset" / "message_dataset.csv"
guardianeye_file = BASE_DIR / "dataset" / "guardianeye_message_examples.csv"
output_file = BASE_DIR / "dataset" / "guardianeye_message_dataset.csv"


# =========================
# LOAD DATASETS
# =========================

original_df = pd.read_csv(original_file)
guardianeye_df = pd.read_csv(guardianeye_file)


print("=== Original Dataset ===")
print("Messages:", len(original_df))

print("\n=== GuardianEye Examples ===")
print("Messages:", len(guardianeye_df))


# =========================
# COMBINE
# =========================

combined_df = pd.concat(
    [original_df, guardianeye_df],
    ignore_index=True
)


# Remove duplicate messages
combined_df = combined_df.drop_duplicates(
    subset=["message"]
)


# Shuffle dataset
combined_df = combined_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# =========================
# SAVE DATASET
# =========================

combined_df.to_csv(
    output_file,
    index=False
)


# =========================
# INFORMATION
# =========================

print("\n=== Combined GuardianEye Dataset ===")
print("Total messages:", len(combined_df))

print("\n=== Label Distribution ===")
print(combined_df["label"].value_counts())

print("\nDataset saved to:")
print(output_file)