import os
import sys
import pandas as pd

# Access project modules
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)

from modules.url_features import extract_features

print("Loading prepared dataset...")

df = pd.read_csv("datasets/prepared_urls.csv")

# Select equal samples from both categories
benign = df[df["label"] == 0].sample(
    n=10000, random_state=42
)

malicious = df[df["label"] == 1].sample(
    n=10000, random_state=42
)

sample = pd.concat([benign, malicious])

print("Total URLs selected:", len(sample))

print("\nExtracting URL features...")

features = []

for url in sample["url"]:
    features.append(extract_features(url))

features_df = pd.DataFrame(features)

features_df["label"] = sample["label"].values

# Compare average feature values
print("\n========== AVERAGE FEATURE VALUES ==========")

print(
    features_df.groupby("label").mean().round(2).T
)

# Compare median feature values
print("\n========== MEDIAN FEATURE VALUES ==========")

print(
    features_df.groupby("label").median().round(2).T
)

print("\nLabel meaning:")
print("0 = Benign")
print("1 = Malicious")

print("\nAnalysis completed successfully!")