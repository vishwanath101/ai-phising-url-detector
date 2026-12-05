import pandas as pd
import joblib
import sys
import os

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from modules.url_features import extract_features

print("Loading model...")

model_data = joblib.load("models/url_model.pkl")
model = model_data["model"]
feature_names = model_data["feature_names"]

print("Loading dataset...")

df = pd.read_csv("datasets/prepared_urls.csv")

benign = df[df["label"] == 0].copy()

def is_homepage(url):
    features = extract_features(url)
    return features["path_length"] == 0

homepages = benign[
    benign["url"].apply(is_homepage)
].copy()

sample = homepages.sample(
    n=min(1000, len(homepages)),
    random_state=42
)

print("\nTesting", len(sample), "benign homepage URLs...")

correct = 0

for url in sample["url"]:

    features = extract_features(url)

    input_data = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    prediction = model.predict(input_data)[0]

    if prediction == 0:
        correct += 1

print("\n========== RESULTS ==========")
print("Tested:", len(sample))
print("Correctly predicted benign:", correct)
print("Incorrectly predicted malicious:", len(sample) - correct)
print(
    "Correct prediction rate:",
    round(correct / len(sample) * 100, 2),
    "%"
)