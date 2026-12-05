import pandas as pd
from urllib.parse import urlparse

df = pd.read_csv("datasets/prepared_urls.csv")

def get_hostname(url):
    url = str(url).strip()

    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    try:
        return urlparse(url).hostname or ""
    except ValueError:
        return ""

df["hostname"] = df["url"].apply(get_hostname)

microsoft_phishing = df[
    (df["hostname"].str.endswith("microsoft.com")) &
    (df["label"] == 1)
]

print("\n========== MICROSOFT PHISHING RECORDS ==========")

print("Total records:", len(microsoft_phishing))

print("\nFirst 20 records:\n")

print(
    microsoft_phishing[["url", "type"]]
    .head(20)
    .to_string(index=False)
)

print("\n========== INSPECTION COMPLETED ==========")