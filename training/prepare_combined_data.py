import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

input_file = PROJECT_ROOT / "datasets" / "combined_urls.csv"

output_file = PROJECT_ROOT / "datasets" / "prepared_urls_updated.csv"

print("Loading combined dataset...")

df = pd.read_csv(input_file)

# Clean URLs
df["url"] = df["url"].astype(str).str.strip()

# Remove empty URLs
df = df[df["url"] != ""]

# Convert labels
df["label"] = df["type"].apply(
    lambda x: 0 if x == "benign" else 1
)

# Save updated dataset
df.to_csv(output_file, index=False)

print("\n========== UPDATED DATASET ==========")

print("Total URLs:", len(df))

print("\nCategory distribution:")
print(df["type"].value_counts())

print("\nBinary label distribution:")
print(df["label"].value_counts())

print("\nDataset saved successfully!")
print(output_file)