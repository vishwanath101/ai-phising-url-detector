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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from modules.url_features import extract_features


print("Loading original dataset...")

df = pd.read_csv(
    PROJECT_ROOT / "datasets" / "prepared_urls.csv"
)

additional = pd.read_csv(
    PROJECT_ROOT / "datasets" / "additional_benign_urls.csv"
)

# Extract registered domains
extractor = tldextract.TLDExtract(suffix_list_urls=())

def get_domain(url):
    result = extractor(url)
    return result.top_domain_under_public_suffix


df["domain"] = df["url"].apply(get_domain)

df = df[df["domain"] != ""].copy()

# Sample original dataset
benign = df[df["label"] == 0].sample(
    n=50000, random_state=42
)

malicious = df[df["label"] == 1].sample(
    n=50000, random_state=42
)

data = pd.concat([benign, malicious])

data = data.sample(
    frac=1, random_state=42
).reset_index(drop=True)

print("Original sample:", len(data))

# Extract features
print("\nExtracting original URL features...")

features = data["url"].apply(extract_features)

X = pd.DataFrame(features.tolist())
y = data["label"].values
groups = data["domain"].values

# Create domain-based split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_index]
X_test = X.iloc[test_index]

y_train = y[train_index]
y_test = y[test_index]

train_domains = set(groups[train_index])
test_domains = set(groups[test_index])

print("\nDomain overlap:",
      len(train_domains & test_domains))

# Prepare additional benign URLs
additional["url"] = additional["url"].astype(str).str.strip()

additional["domain"] = additional["url"].apply(get_domain)

additional = additional[additional["domain"] != ""]

# Only add URLs whose domains are not in the test set
additional = additional[
    ~additional["domain"].isin(test_domains)
]

# Avoid exact URL duplicates in original data
existing_urls = set(data["url"])

additional = additional[
    ~additional["url"].isin(existing_urls)
]

print("\nAdditional URLs eligible for training:",
      len(additional))

# Extract features for additional URLs
if len(additional) > 0:

    additional_features = additional["url"].apply(
        extract_features
    )

    X_additional = pd.DataFrame(
        additional_features.tolist()
    )

    X_additional = X_additional[X.columns]

    y_additional = [0] * len(X_additional)

else:
    X_additional = pd.DataFrame(columns=X.columns)
    y_additional = []

# Train original model
print("\n========== MODEL A: ORIGINAL DATASET ==========")

model_original = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model_original.fit(X_train, y_train)

pred_original = model_original.predict(X_test)

print("Accuracy:",
      round(accuracy_score(y_test, pred_original) * 100, 2),
      "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    pred_original,
    target_names=["Benign", "Malicious"]
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, pred_original))

# Train augmented model
print("\n========== MODEL B: AUGMENTED DATASET ==========")

X_train_augmented = pd.concat(
    [X_train, X_additional],
    ignore_index=True
)

y_train_augmented = list(y_train) + y_additional

model_augmented = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model_augmented.fit(
    X_train_augmented,
    y_train_augmented
)

pred_augmented = model_augmented.predict(X_test)

print("Accuracy:",
      round(accuracy_score(y_test, pred_augmented) * 100, 2),
      "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    pred_augmented,
    target_names=["Benign", "Malicious"]
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, pred_augmented))

# Final comparison
print("\n========== FINAL COMPARISON ==========")

print("Original accuracy:",
      round(accuracy_score(y_test, pred_original) * 100, 2),
      "%")

print("Augmented accuracy:",
      round(accuracy_score(y_test, pred_augmented) * 100, 2),
      "%")

print("Additional training URLs:",
      len(additional))

print("\nExperiment completed!")