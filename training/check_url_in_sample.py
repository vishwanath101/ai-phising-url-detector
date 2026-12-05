import pandas as pd

df = pd.read_csv("datasets/prepared_urls.csv")

# Recreate the same sampling used during model training
benign = df[df["label"] == 0].sample(
    n=50000,
    random_state=42
)

malicious = df[df["label"] == 1].sample(
    n=50000,
    random_state=42
)

sample = pd.concat([benign, malicious])

test_urls = [
    "mp3raid.com/music/krizz_kaliko.html",
    "br-icloud.com.br"
]

for url in test_urls:

    result = sample[sample["url"] == url]

    print("\nURL:", url)

    if len(result) > 0:
        print("Present in training sample: YES")
    else:
        print("Present in training sample: NO")