import pandas as pd

df = pd.read_csv('ca_solar.csv', low_memory=False)

# Keep only residential
residential = df[df['customer_segment'].isin(['RES_SF', 'RES_MF', 'RES'])]

# Keep only columns you need. well, really only need installation date and zip code, but keeping a few more for potential future analysis
cols = ['installation_date', 'zip_code', 'PV_system_size_DC', 
        'total_installed_price', 'third_party_owned', 'customer_segment']
residential = residential[cols]
# Keep only valid CA zip codes (5 digits, starts with 9)
residential['zip_code'] = residential['zip_code'].astype(str).str.strip().str.split('.').str[0]
residential = residential[residential['zip_code'].str.match(r'^9\d{4}$')]

# Parse date, extract year
residential['installation_date'] = pd.to_datetime(residential['installation_date'])
residential['year'] = residential['installation_date'].dt.year

# Count adoptions per zip code per year
adoptions = residential.groupby(['zip_code', 'year']).size().reset_index(name='new_installs')

print(adoptions.head(20))
print(f"\nTotal residential installs: {len(residential):,}")

adoptions.to_csv('zip_year_adoptions.csv', index=False)
print("Saved zip_year_adoptions.csv")