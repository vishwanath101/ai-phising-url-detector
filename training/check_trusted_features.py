import pandas as pd
import sys
import os

# Add project root directory to Python path
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from modules.url_features import extract_features

websites = [
    "https://www.google.com",
    "https://www.microsoft.com",
    "https://www.wikipedia.org",
    "https://www.youtube.com",
    "https://www.amazon.com",
    "https://www.facebook.com"
]

for url in websites:

    print("\nURL:", url)

    features = extract_features(url)

    for name, value in features.items():
        print(name, ":", value)