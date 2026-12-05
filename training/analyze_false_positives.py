import sys
from pathlib import Path

import pandas as pd

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from modules.url_features import extract_features

print("Loading dataset...")

df = pd.read_csv(PROJECT_ROOT / "datasets" / "prepared_urls.csv")

# Create balanced samples
benign = df[df["label"] == 0].sample(n=5000, random_state=42)
malicious = df[df["label"] == 1].sample(n=5000, random_state=42)

print("Extracting benign URL features...")

benign_features = pd.DataFrame(
    [extract_features(url) for url in benign["url"]]
)

print("Extracting malicious URL features...")

malicious_features = pd.DataFrame(
    [extract_features(url) for url in malicious["url"]]
)

test_urls = [
    "https://www.google.com",
    "https://www.microsoft.com",
    "https://www.wikipedia.org",
    "https://www.youtube.com",
    "https://www.amazon.com",
    "https://www.facebook.com"
]

print("\n========== FEATURE INVESTIGATION ==========")

for url in test_urls:

    print("\n" + "=" * 65)
    print("TEST WEBSITE:", url)
    print("=" * 65)

    features = extract_features(url)

    for feature, value in features.items():

        benign_median = benign_features[feature].median()
        malicious_median = malicious_features[feature].median()

        benign_percentile = (
            benign_features[feature] <= value
        ).mean() * 100

        malicious_percentile = (
            malicious_features[feature] <= value
        ).mean() * 100

        print(f"\nFeature: {feature}")
        print("Website value:", round(value, 4))
        print("Benign median:", round(benign_median, 4))
        print("Malicious median:", round(malicious_median, 4))

        print(
            "Benign percentile:",
            round(benign_percentile, 2), "%"
        )

        print(
            "Malicious percentile:",
            round(malicious_percentile, 2), "%"
        )

print("\n========== INVESTIGATION COMPLETED ==========")