import pandas as pd
import tldextract
from sklearn.model_selection import GroupShuffleSplit

print("Loading dataset...")

df = pd.read_csv("datasets/prepared_urls.csv")

extractor = tldextract.TLDExtract(suffix_list_urls=())

def get_domain(url):
    result = extractor(str(url))

    if result.domain and result.suffix:
        return result.domain + "." + result.suffix

    return None


df["registered_domain"] = df["url"].apply(get_domain)

# Count URLs without an extractable registered domain
missing_count = df["registered_domain"].isna().sum()

print("URLs without registered domains:", missing_count)

# Remove missing domains for this investigation only
df = df.dropna(subset=["registered_domain"]).copy()

# Create balanced sample
benign = df[df["label"] == 0].sample(n=50000, random_state=42)
malicious = df[df["label"] == 1].sample(n=50000, random_state=42)

sample = pd.concat([benign, malicious]).reset_index(drop=True)

groups = sample["registered_domain"]

# Recreate domain-based split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(sample, sample["label"], groups)
)

sample["split"] = "TRAINING"
sample.loc[test_index, "split"] = "TESTING"

websites = [
    "google.com",
    "microsoft.com",
    "wikipedia.org",
    "youtube.com",
    "amazon.com",
    "facebook.com"
]

print("\n========== DOMAIN INVESTIGATION ==========")

for website in websites:

    print("\nWebsite:", website)

    # Complete dataset
    all_records = df[df["registered_domain"] == website]

    print("\nComplete dataset:")
    print("Total URLs:", len(all_records))

    if len(all_records) > 0:
        print(all_records["type"].value_counts().to_string())

    # Experiment sample
    records = sample[sample["registered_domain"] == website]

    print("\nExperiment sample:")
    print("Total URLs:", len(records))

    if len(records) > 0:

        print("\nLabels:")
        print(
            records["label"]
            .value_counts()
            .rename(index={0: "Benign", 1: "Malicious"})
            .to_string()
        )

        print("\nSplit:")
        print(records["split"].value_counts().to_string())

print("\n========== INVESTIGATION COMPLETED ==========")