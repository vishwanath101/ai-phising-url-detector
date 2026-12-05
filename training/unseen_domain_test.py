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

df = df[df["domain"] != ""].copy()

# Sample 50,000 URLs from each class
benign = df[df["label"] == 0].sample(
    n=50000, random_state=42
)

malicious = df[df["label"] == 1].sample(
    n=50000, random_state=42
)

data = pd.concat([benign, malicious])
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Total URLs:", len(data))

# Extract URL features
print("\nExtracting features...")

features = data["url"].apply(extract_features)

X = pd.DataFrame(features.tolist())
y = data["label"].values
groups = data["domain"].values

# Split by registered domain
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

print("\n========== DOMAIN CHECK ==========")
print("Training URLs:", len(train_index))
print("Testing URLs:", len(test_index))
print("Training domains:", len(train_domains))
print("Testing domains:", len(test_domains))
print("Overlapping domains:", len(train_domains & test_domains))

assert len(train_domains & test_domains) == 0

# Train model
print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate on the complete unseen-domain test set
predictions = model.predict(X_test)

print("\n========== FULL TEST RESULTS ==========")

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

# Select 50 URLs from each class
test_data = data.iloc[test_index].copy()

benign_test = test_data[test_data["label"] == 0].sample(
    n=50, random_state=42
)

malicious_test = test_data[test_data["label"] == 1].sample(
    n=50, random_state=42
)

selected = pd.concat([benign_test, malicious_test])
selected = selected.sample(frac=1, random_state=42)

selected_X = X.loc[selected.index]
selected_y = y[selected.index]

selected_predictions = model.predict(selected_X)

# Save 100 URL results
results = selected[["url", "type", "label", "domain"]].copy()
results["prediction"] = selected_predictions
results["correct"] = (
    results["label"] == results["prediction"]
)

output_path = PROJECT_ROOT / "datasets" / "unseen_domain_results.csv"

results.to_csv(output_path, index=False)

print("\n========== 100 URL TEST ==========")
print("Total URLs tested:", len(results))
print("Correct predictions:", int(results["correct"].sum()))
print("Incorrect predictions:", int((~results["correct"]).sum()))

print(
    "Accuracy:",
    round(results["correct"].mean() * 100, 2),
    "%"
)

print("\nResults saved to:", output_path)

print("\nExperiment completed!")