import pandas as pd
import tldextract

df = pd.read_csv("datasets/prepared_urls.csv")

extractor = tldextract.TLDExtract(suffix_list_urls=())

def get_domain(url):
    result = extractor(str(url))

    if result.domain and result.suffix:
        return result.domain + "." + result.suffix

    return None

df["registered_domain"] = df["url"].apply(get_domain)

websites = ["google.com", "microsoft.com"]

for website in websites:

    print("\n" + "=" * 70)
    print("WEBSITE:", website)
    print("=" * 70)

    records = df[
        (df["registered_domain"] == website) &
        (df["label"] == 1)
    ]

    print("Total malicious-labelled records:", len(records))

    print("\nFirst 20 malicious-labelled URLs:\n")

    for _, row in records.head(20).iterrows():
        print("Type:", row["type"])
        print("URL:", row["url"])
        print("-" * 60)