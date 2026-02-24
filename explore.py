import pandas as pd

df = pd.read_csv('ca_solar.csv', low_memory=False)

# What customer segments exist?
print(df['customer_segment'].value_counts())
print()

# Date range of the data
print("Date range:", df['installation_date'].min(), "to", df['installation_date'].max())
print()

# How many unique zip codes?
print("Unique zip codes:", df['zip_code'].nunique())
print()

# Any missing zip codes?
print("Missing zip codes:", df['zip_code'].isna().sum())