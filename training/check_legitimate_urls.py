import pandas as pd
from urllib.parse import urlparse

df = pd.read_csv("datasets/prepared_urls.csv")

websites = [
    "google.com",
    "microsoft.com",
    "wikipedia.org",
    "youtube.com",
    "amazon.com",
    "facebook.com"
]

def get_hostname(url):
    url = str(url).strip()

    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    try:
        return urlparse(url).hostname or ""
    except ValueError:
        return ""


df["hostname"] = df["url"].apply(get_hostname)

print("\n========== WEBSITE LABEL ANALYSIS ==========")

for website in websites:

    matches = df[
        df["hostname"].apply(
            lambda host: host == website or host.endswith("." + website)
        )
    ]

    print("\nWebsite:", website)
    print("Total records:", len(matches))

    if len(matches) == 0:
        print("No matching records found.")
        continue

    print("\nLabel distribution:")
    print(matches["type"].value_counts())

    print("\nExamples:")
    print(matches[["url", "type", "label"]].head(5).to_string(index=False))

print("\n========== ANALYSIS COMPLETED ==========")