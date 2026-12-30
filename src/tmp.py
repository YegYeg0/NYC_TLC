import pandas as pd

df_raw = pd.read_parquet("../data/raw/yellow_tripdata_2025-01.parquet")
print("raw dataset ++++++++++++++++++++++++++++++++++++")

print(df_raw.head())
print(df_raw.info())
print(df_raw.describe())
print("++++++++++++++++++++++++++++++++++++++++++++++++++++")

df_processed = pd.read_parquet("../data/processed/train_ml.parquet")

print("processed dataset")
print(df_processed.head())
print(df_processed.info())
print(df_processed.describe())




