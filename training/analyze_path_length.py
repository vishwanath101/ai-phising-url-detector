import pandas as pd
import sys
import os

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from modules.url_features import extract_features

print("Loading dataset...")

df = pd.read_csv("datasets/prepared_urls.csv")

# Take a balanced sample
benign = df[df["label"] == 0].sample(
    n=10000, random_state=42
)

malicious = df[df["label"] == 1].sample(
    n=10000, random_state=42
)

data = pd.concat([benign, malicious])

print("\nExtracting features...")

data["path_length"] = data["url"].apply(
    lambda url: extract_features(url)["path_length"]
)

print("\n========== PATH LENGTH ANALYSIS ==========")

print("\nAverage path length by category:")

print(
    data.groupby("label")["path_length"].mean()
)

print("\nMedian path length by category:")

print(
    data.groupby("label")["path_length"].median()
)

print("\nURLs with zero path length:")

print(
    data.groupby("label")["path_length"]
    .apply(lambda x: (x == 0).sum())
)

print("\nPercentage with zero path length:")

print(
    data.groupby("label")["path_length"]
    .apply(lambda x: (x == 0).mean() * 100)
)

print("\n========== ANALYSIS COMPLETED ==========")