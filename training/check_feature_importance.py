import joblib
import pandas as pd

print("Loading trained model...")

data = joblib.load("models/url_model.pkl")

model = data["model"]
feature_names = data["feature_names"]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ANALYSIS ==========")

for _, row in importance.iterrows():
    print(
        f"{row['Feature']:<25} "
        f"{row['Importance']:.5f}"
    )

print("\n========== TOP 5 FEATURES ==========")

print(importance.head(5).to_string(index=False))

print("\n========== ANALYSIS COMPLETED ==========")