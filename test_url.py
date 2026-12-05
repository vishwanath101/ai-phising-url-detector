import joblib
import pandas as pd

from modules.url_features import extract_features

# Load the trained model
saved_data = joblib.load("models/url_model.pkl")

model = saved_data["model"]
feature_names = saved_data["feature_names"]

print("====================================")
print("     URL PHISHING DETECTION SYSTEM")
print("====================================")

# Get URL from user
url = input("\nEnter a URL to check: ").strip()

# Remove accidental punctuation at the end
url = url.rstrip(".,;")

# Extract URL features
features = extract_features(url)

# Convert features into DataFrame
input_data = pd.DataFrame([features])

# Maintain the same feature order used during training
input_data = input_data[feature_names]

# Display extracted features
print("\n========== EXTRACTED FEATURES ==========")

for name, value in features.items():
    print(f"{name}: {value}")

# Predict URL category
prediction = model.predict(input_data)[0]

# Get prediction probabilities
probabilities = model.predict_proba(input_data)[0]

print("\n========== PREDICTION PROBABILITIES ==========")
print(f"Benign: {probabilities[0] * 100:.2f}%")
print(f"Malicious: {probabilities[1] * 100:.2f}%")

print("\n========== FINAL RESULT ==========")

if prediction == 0:
    print("BENIGN: This URL belongs to the benign category.")
else:
    print("MALICIOUS: This URL may be dangerous.")

# Display feature importance
print("\n========== FEATURE IMPORTANCE ==========")

importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df.to_string(index=False))

print("\n====================================")
print("           SCAN COMPLETED")
print("====================================")