import pandas as pd

# Load the dataset
df = pd.read_csv("datasets/malicious_phish.csv")

print("Original dataset shape:", df.shape)

# Remove empty URLs
df = df.dropna(subset=["url"])

# Remove extra spaces
df["url"] = df["url"].astype(str).str.strip()

# Remove empty URLs
df = df[df["url"] != ""]

# Remove duplicate URLs
df = df.drop_duplicates(subset=["url"])

# Convert labels into binary classes
df["label"] = df["type"].apply(
    lambda x: 0 if x == "benign" else 1
)

print("\nPrepared dataset shape:", df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nLabel meaning:")
print("0 = Benign (Safe category in dataset)")
print("1 = Malicious (Phishing, Malware, Defacement)")

# Save prepared dataset
df.to_csv("datasets/prepared_urls.csv", index=False)

print("\nPrepared dataset saved successfully!")
print("\nOriginal type distribution:")
print(df["type"].value_counts(dropna=False))

print("\nLabel distribution including missing values:")
print(df["label"].value_counts(dropna=False))

print("\nFirst 10 records:")
print(df[["url", "type", "label"]].head(10))