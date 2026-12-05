import pandas as pd

# Load the dataset
df = pd.read_csv("datasets/malicious_phish.csv")

# Display first 10 rows
print("\nFIRST 10 ROWS:")
print(df.head(10))

# Display column names
print("\nCOLUMN NAMES:")
print(df.columns)

# Display total rows and columns
print("\nDATASET SHAPE:")
print(df.shape)

# Count each category
print("\nCATEGORY DISTRIBUTION:")
print(df["type"].value_counts())

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())