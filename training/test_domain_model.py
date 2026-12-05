import pandas as pd
import joblib
import sys
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

import tldextract

from modules.url_features import extract_features

print("Loading dataset...")

df = pd.read_csv("datasets/prepared_urls.csv")

extractor = tldextract.TLDExtract(suffix_list_urls=())

def get_registered_domain(url):
    result = extractor(url)

    if result.domain and result.suffix:
        return result.domain + "." + result.suffix

    return result.domain or ""


df["registered_domain"] = df["url"].apply(
    get_registered_domain
)

df = df[df["registered_domain"] != ""]

benign = df[df["label"] == 0].sample(
    n=50000, random_state=42
)

malicious = df[df["label"] == 1].sample(
    n=50000, random_state=42
)

data = pd.concat([benign, malicious])
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

X = pd.DataFrame(
    data["url"].apply(extract_features).tolist()
)

y = data["label"]
groups = data["registered_domain"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X.iloc[train_idx], y.iloc[train_idx])

os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "feature_names": list(X.columns)
    },
    "models/domain_url_model.pkl"
)

print("\nDomain-based model saved!")

# Test trusted website examples
websites = [
    "https://www.google.com",
    "https://www.microsoft.com",
    "https://www.wikipedia.org",
    "https://www.youtube.com",
    "https://www.amazon.com",
    "https://www.facebook.com"
]

print("\n========== TRUSTED WEBSITE TEST ==========")

for url in websites:

    features = extract_features(url)

    input_data = pd.DataFrame(
        [features],
        columns=X.columns
    )

    probabilities = model.predict_proba(input_data)[0]

    prediction = model.predict(input_data)[0]

    print("\nURL:", url)
    print("Benign probability:", round(probabilities[0] * 100, 2), "%")
    print("Malicious probability:", round(probabilities[1] * 100, 2), "%")

    print(
        "Prediction:",
        "BENIGN" if prediction == 0 else "MALICIOUS"
    )

print("\n========== TEST COMPLETED ==========")