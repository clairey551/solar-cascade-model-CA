from census import Census
import pandas as pd

API_KEY = "7fd23bfe7ebe0cd1b2d197fa8372bd3c96fee939"
c = Census(API_KEY)

print("Fetching median household income by zip code for California...")
print("(This fetches all US zip codes, may take a minute...)")

# THIS LINE was missing - actually fetches the data
data = c.acs5.get(
    ('NAME', 'B19013_001E'),
    {'for': 'zip code tabulation area:*'}
)

df = pd.DataFrame(data)
df = df.rename(columns={
    'B19013_001E': 'median_income',
    'zip code tabulation area': 'zip_code'
})
df['median_income'] = pd.to_numeric(df['median_income'], errors='coerce')
df = df[['zip_code', 'median_income']].dropna()
df = df[df['median_income'] > 0]  # remove Census error codes
df = df[df['zip_code'].str.match(r'^9[0-6]\d{3}$')]  # CA only

print(f"Got income data for {len(df)} California zip codes")
print(df.describe())
df.to_csv('zip_income.csv', index=False)
print("Saved zip_income.csv")