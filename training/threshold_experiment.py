import sys
from pathlib import Path

import pandas as pd
import tldextract

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from modules.url_features import extract_features

print("Loading dataset...")

df = pd.read_csv(
    PROJECT_ROOT / "datasets" / "prepared_urls.csv"
)

extractor = tldextract.TLDExtract(suffix_list_urls=())

def get_domain(url):
    result = extractor(url)
    return result.top_domain_under_public_suffix

df["domain"] = df["url"].apply(get_domain)
df = df[df["domain"] != ""].copy()

benign = df[df["label"] == 0].sample(
    n=50000, random_state=42
)

malicious = df[df["label"] == 1].sample(
    n=50000, random_state=42
)

data = pd.concat([benign, malicious])
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Total URLs:", len(data))

print("\nExtracting features...")

features = data["url"].apply(extract_features)

X = pd.DataFrame(features.tolist())
y = data["label"].values
groups = data["domain"].values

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

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

# Get probability of malicious class (label 1)
malicious_column = list(model.classes_).index(1)

probabilities = model.predict_proba(X_test)[:, malicious_column]

# Test different thresholds
thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]

results = []

print("\n========== THRESHOLD COMPARISON ==========")

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append({
        "Threshold": threshold,
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2),
        "False Positives": int(fp),
        "False Negatives": int(fn)
    })

    print(f"\nThreshold: {threshold}")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")
    print("False Positives:", fp)
    print("False Negatives:", fn)

# Save comparison
results_df = pd.DataFrame(results)

output_path = PROJECT_ROOT / "datasets" / "threshold_results.csv"

results_df.to_csv(output_path, index=False)

print("\n========== FINAL SUMMARY ==========")
print(results_df.to_string(index=False))

print("\nResults saved to:", output_path)
print("\nThreshold experiment completed!")