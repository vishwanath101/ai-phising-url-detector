import pandas as pd
import sys
import os

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from modules.url_features import extract_features

print("Loading dataset...")

df = pd.read_csv("datasets/prepared_urls.csv")

print("Extracting path lengths...")

df["path_length"] = df["url"].apply(
    lambda url: extract_features(url)["path_length"]
)

print("\n========== PATH LENGTH DISTRIBUTION ==========")

for label, name in [(0, "BENIGN"), (1, "MALICIOUS")]:

    subset = df[df["label"] == label]

    zero_path = (subset["path_length"] == 0).sum()

    print("\n", name)
    print("Total URLs:", len(subset))
    print("URLs with empty paths:", zero_path)
    print(
        "Percentage:",
        round(zero_path / len(subset) * 100, 2),
        "%"
    )

print("\n========== COMPLETED ==========")