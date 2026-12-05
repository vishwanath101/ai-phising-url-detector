from flask import Flask, request, render_template
import joblib
import pandas as pd

from modules.url_features import extract_features

app = Flask(__name__)

# Load trained URL detection model
print("Loading URL detection model...")

model_data = joblib.load("models/url_model.pkl")

model = model_data["model"]
feature_names = model_data["feature_names"]

print("URL model loaded successfully!")


# Homepage
@app.route("/")
def home():
    return render_template("index.html")


# URL detection
@app.route("/check_url", methods=["POST"])
def check_url():

    url = request.form.get("url", "").strip()

    if not url:
        return "Please enter a URL."

    # Extract URL features
    features = extract_features(url)

    # Prepare input for machine learning model
    input_data = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    # Predict malicious probability
    malicious_column = list(model.classes_).index(1)

    probability = model.predict_proba(
        input_data
    )[0][malicious_column] * 100

    # Classification
    if probability >= 50:
        result = "POTENTIALLY MALICIOUS"
    else:
        result = "LIKELY BENIGN"

    probability = round(probability, 2)

    return render_template(
        "index.html",
        result=result,
        probability=probability,
        checked_url=url
    )


if __name__ == "__main__":
    app.run(debug=True)