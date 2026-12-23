import pandas as pd

df = pd.read_parquet("data/demo_stream.parquet")

print("\n--- DATASET OVERVIEW ---")
print("Shape:", df.shape)

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DATASET SUMMARY ---")
print(df.describe())