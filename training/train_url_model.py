import pandas as pd
import joblib
import sys
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.url_features import extract_features

print("Loading prepared dataset...")

df = pd.read_csv("datasets/prepared_urls.csv")

# Use a balanced sample
benign = df[df["label"] == 0].sample(n=50000, random_state=42)
malicious = df[df["label"] == 1].sample(n=50000, random_state=42)

data = pd.concat([benign, malicious])
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Sample size:", len(data))

# Extract 20 features
print("\nExtracting URL features...")

features = data["url"].apply(extract_features)

X = pd.DataFrame(features.tolist())
y = data["label"]

print("Feature extraction completed!")
print("Number of features:", X.shape[1])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train Random Forest
print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL EVALUATION ==========")

print("Model Accuracy:", round(accuracy * 100, 2), "%")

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

# Save model and feature names
os.makedirs("models", exist_ok=True)

model_data = {
    "model": model,
    "feature_names": list(X.columns)
}

joblib.dump(model_data, "models/url_model.pkl")

print("\nModel saved successfully!")
print("Features used:", len(X.columns))
print("Location: models/url_model.pkl")