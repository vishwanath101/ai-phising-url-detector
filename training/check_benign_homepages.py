import pandas as pd
from urllib.parse import urlparse

print("Loading dataset...")

df = pd.read_csv("datasets/prepared_urls.csv")

benign = df[df["label"] == 0].copy()

def is_homepage(url):
    url = str(url).strip()

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)

    return (
        parsed.path in ["", "/"]
        and parsed.query == ""
    )

benign["is_homepage"] = benign["url"].apply(is_homepage)

print("\n========== BENIGN HOMEPAGE ANALYSIS ==========")

print("Total benign URLs:", len(benign))
print("Homepage URLs:", benign["is_homepage"].sum())

print(
    "Percentage:",
    round(benign["is_homepage"].mean() * 100, 2),
    "%"
)

print("\nSample homepage URLs:")

print(
    benign[benign["is_homepage"]]["url"].head(20).to_string(index=False)
)