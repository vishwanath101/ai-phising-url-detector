import pandas as pd
import numpy as np
import sys
import os
import joblib
import tldextract

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from modules.url_features import extract_features

print("Loading dataset...")

df = pd.read_csv("datasets/prepared_urls.csv")

# Extract registered domain without downloading suffix lists
extractor = tldextract.TLDExtract(suffix_list_urls=())

def get_registered_domain(url):

    result = extractor(url)

    if result.domain and result.suffix:
        return result.domain + "." + result.suffix

    return result.domain or result.domain

print("\nExtracting registered domains...")

df["registered_domain"] = df["url"].apply(
    get_registered_domain
)

# Remove records with no identifiable domain
df = df[df["registered_domain"] != ""]

# Take a balanced sample
benign = df[df["label"] == 0].sample(
    n=50000,
    random_state=42
)

malicious = df[df["label"] == 1].sample(
    n=50000,
    random_state=42
)

data = pd.concat([benign, malicious])
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Total sample:", len(data))
print("Unique registered domains:", data["registered_domain"].nunique())

# Extract features
print("\nExtracting URL features...")

features = data["url"].apply(extract_features)

X = pd.DataFrame(features.tolist())
y = data["label"]
groups = data["registered_domain"]

# Split by registered domain
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

train_domains = set(groups.iloc[train_indices])
test_domains = set(groups.iloc[test_indices])

print("\n========== DOMAIN SPLIT ==========")

print("Training URLs:", len(X_train))
print("Testing URLs:", len(X_test))
print("Training domains:", len(train_domains))
print("Testing domains:", len(test_domains))

print(
    "Overlapping domains:",
    len(train_domains.intersection(test_domains))
)

# Train a fresh model
print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\n========== DOMAIN-BASED RESULTS ==========")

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

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, predictions))

print("\n========== EVALUATION COMPLETED ==========")