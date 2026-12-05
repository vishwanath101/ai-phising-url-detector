import re
import ipaddress
import math
from collections import Counter
from urllib.parse import urlparse


def calculate_entropy(text):
    if not text:
        return 0

    counts = Counter(text)
    length = len(text)

    entropy = -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )

    return entropy


def extract_features(url):

    url = str(url).strip()

    # Remove accidental punctuation
    url = url.rstrip(".,;")

    # Add scheme if missing
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url

    try:
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()
        scheme = parsed.scheme
        path = parsed.path
        query = parsed.query

    except ValueError:
        hostname = ""
        scheme = ""
        path = ""
        query = ""

    # Check whether hostname is an IP address
    try:
        ipaddress.ip_address(hostname)
        is_ip = 1
    except ValueError:
        is_ip = 0

    # Count subdomains
    if is_ip or not hostname:
        subdomain_count = 0
    else:
        parts = hostname.split(".")
        subdomain_count = max(0, len(parts) - 2)

    features = {

        # Existing 15 features
        "url_length": len(url),
        "domain_length": len(hostname),
        "is_https": int(scheme == "https"),
        "is_domain_ip": is_ip,
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_slashes": url.count("/"),
        "has_at_symbol": int("@" in url),
        "num_question_marks": url.count("?"),
        "num_equal_signs": url.count("="),
        "num_underscores": url.count("_"),
        "num_percent": url.count("%"),
        "num_ampersands": url.count("&"),
        "has_suspicious_word": int(
            any(
                word in url.lower()
                for word in [
                    "login", "verify", "update",
                    "password", "bank", "secure", "account"
                ]
            )
        ),

        # Five new features
        "subdomain_count": subdomain_count,
        "hostname_entropy": calculate_entropy(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "hostname_special_chars": sum(
            not (c.isalnum() or c in ".-")
            for c in hostname
        )
    }

    return features


if __name__ == "__main__":

    sample_url = "https://login.example-security.com/account/verify?id=123"

    result = extract_features(sample_url)

    print("\nURL FEATURE EXTRACTION")
    print("======================")

    for feature, value in result.items():
        print(f"{feature}: {value}")

    print("\nTotal features:", len(result))