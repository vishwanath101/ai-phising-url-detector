import sys
from pathlib import Path

import pandas as pd
import tldextract

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from modules.url_features import extract_features


# Load dataset
print("Loading dataset...")

df = pd.read_csv(
    PROJECT_ROOT / "datasets" / "prepared_urls.csv"
)

# Extract registered domains
extractor = tldextract.TLDExtract(suffix_list_urls=())

def get_domain(url):
    result = extractor(url)
    return result.top_domain_under_public_suffix


df["domain"] = df["url"].apply(get_domain)

# Remove URLs without registered domains
df = df[df["domain"] != ""]

# Balanced sampling
benign = df[df["label"] == 0].sample(
    n=50000, random_state=42
)

malicious = df[df["label"] == 1].sample(
    n=50000, random_state=42
)

data = pd.concat([benign, malicious])
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Total URLs:", len(data))

# Extract features
print("\nExtracting URL features...")

features = data["url"].apply(extract_features)

X = pd.DataFrame(features.tolist())
y = data["label"].values
groups = data["domain"].values

print("Total features:", len(X.columns))

# Create one domain-based split for all experiments
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups)
)

# Feature experiments
experiments = {
    "Original (20 features)": list(X.columns),

    "Without path_length": [
        col for col in X.columns
        if col != "path_length"
    ],

    "Without num_slashes": [
        col for col in X.columns
        if col != "num_slashes"
    ]
}

# Test websites
test_urls = [
    "https://www.google.com",
    "https://www.microsoft.com",
    "https://www.youtube.com",
    "https://www.wikipedia.org",
    "https://www.amazon.com",
    "https://www.facebook.com"
]

print("\n========== FEATURE ABLATION RESULTS ==========")

for experiment_name, selected_features in experiments.items():

    print("\n\n====================================")
    print(experiment_name)
    print("====================================")

    X_train = X.iloc[train_index][selected_features]
    X_test = X.iloc[test_index][selected_features]

    y_train = y[train_index]
    y_test = y[test_index]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("Number of features:", len(selected_features))

    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions) * 100, 2),
        "%"
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Benign", "Malicious"]
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Test legitimate website homepages
    print("\n========== WEBSITE TESTING ==========")

    for url in test_urls:

        extracted = extract_features(url)

        input_data = pd.DataFrame(
            [[extracted[col] for col in selected_features]],
            columns=selected_features
        )

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        benign_probability = probabilities[
            list(model.classes_).index(0)
        ]

        malicious_probability = probabilities[
            list(model.classes_).index(1)
        ]

        result = "BENIGN" if prediction == 0 else "MALICIOUS"

        print("\nWebsite:", url)
        print("Benign probability:", round(benign_probability * 100, 2), "%")
        print("Malicious probability:", round(malicious_probability * 100, 2), "%")
        print("Prediction:", result)

print("\n========== EXPERIMENT COMPLETED ==========")