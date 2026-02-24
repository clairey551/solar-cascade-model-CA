import geopandas as gpd
import pandas as pd

print("Loading shapes...")
gdf = gpd.read_file('zcta_shapes/tl_2023_us_zcta520.shp')

# Filter to CA zip codes only
gdf = gdf[gdf['ZCTA5CE20'].str.match(r'^9[0-6]\d{3}$')]
print(f"CA zip codes in shapefile: {len(gdf)}")

# Find adjacent zip codes (shared borders)
print("Finding neighbors... (slow, ~2 mins)")
neighbors = []
for idx, row in gdf.iterrows():
    touching = gdf[gdf.geometry.touches(row.geometry)]
    for _, neighbor in touching.iterrows():
        neighbors.append({'zip': row['ZCTA5CE20'], 'neighbor': neighbor['ZCTA5CE20']})

edges = pd.DataFrame(neighbors)
edges.to_csv('zip_edges.csv', index=False)
print(f"Saved {len(edges)} edges to zip_edges.csv")