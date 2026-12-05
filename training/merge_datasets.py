import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

old_file = PROJECT_ROOT / "datasets" / "malicious_phish.csv"
new_file = PROJECT_ROOT / "datasets" / "additional_benign_urls.csv"
output_file = PROJECT_ROOT / "datasets" / "combined_urls.csv"

print("Loading original dataset...")

old_df = pd.read_csv(old_file)

print("Loading additional benign URLs...")

new_df = pd.read_csv(new_file)

# Keep only required columns
old_df = old_df[["url", "type"]]
new_df = new_df[["url", "type"]]

# Combine datasets
combined = pd.concat(
    [old_df, new_df],
    ignore_index=True
)

# Clean URL values
combined["url"] = combined["url"].astype(str).str.strip()
combined["type"] = combined["type"].astype(str).str.strip().str.lower()

# Remove empty URLs
combined = combined[combined["url"] != ""]

# Check conflicting labels before removing duplicates
conflicts = (
    combined.groupby("url")["type"]
    .nunique()
)

conflicting_urls = conflicts[conflicts > 1]

print("\nConflicting URLs:", len(conflicting_urls))

# Remove URLs with conflicting labels
combined = combined[
    ~combined["url"].isin(conflicting_urls.index)
]

# Remove exact duplicate URLs
combined = combined.drop_duplicates(subset=["url"])

# Save combined dataset
combined.to_csv(output_file, index=False)

print("\n========== MERGE SUMMARY ==========")

print("Original dataset rows:", len(old_df))
print("Additional URLs:", len(new_df))
print("Final dataset rows:", len(combined))

print("\nCategory distribution:")
print(combined["type"].value_counts())

print("\nSaved successfully:")
print(output_file)