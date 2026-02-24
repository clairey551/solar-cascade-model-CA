import pandas as pd

print("Loading file... this will take a few minutes")

chunks = pd.read_csv('TTS_LBNL_public_file_29-Sep-2025_all.csv', chunksize=100000, low_memory=False)
ca_data = pd.concat([chunk[chunk['state'] == 'CA'] for chunk in chunks])

print(f"Done! Found {len(ca_data)} California rows")
print(ca_data.columns.tolist())
ca_data.to_csv('ca_solar.csv', index=False)
print("Saved as ca_solar.csv")
