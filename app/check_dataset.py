import pandas as pd

# Lokasi dataset
dataset_path = "dataset/urls.csv"

# Baca dataset
data = pd.read_csv(dataset_path)

# Paparkan dataset
print("=== GuardianEye Dataset ===")
print(data)

# Paparkan jumlah data
print("\n=== Dataset Information ===")
print(f"Total URLs: {len(data)}")

# Kira label
print("\n=== Label Count ===")
print(data["label"].value_counts())

print("\n0 = Legitimate")
print("1 = Phishing")