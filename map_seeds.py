import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

seed_zips = ['92284','90013','95242','93620','90040',
             '91750','95640','95043','91203','90804']

# Load adoption data first to get valid CA zips
adoptions = pd.read_csv('zip_year_adoptions.csv')
# normalize adoptions zip_code to 5-char strings
adoptions['zip_code'] = adoptions['zip_code'].astype(str).str.zfill(5)
valid_zips = set(adoptions['zip_code'])

# Load shapefile, rename, filter to CA solar zips only
gdf = gpd.read_file('zcta_shapes/tl_2023_us_zcta520.shp')
gdf = gdf.rename(columns={'ZCTA5CE20': 'zip_code'})
# normalize shapefile zip codes as strings
gdf['zip_code'] = gdf['zip_code'].astype(str).str.zfill(5)

# Keep only zips that appear in the adoption data first
gdf = gdf[gdf['zip_code'].isin(valid_zips)]

# Convert to WGS84 to compute centroids (lon/lat) and filter to California
gdf_wgs = gdf.to_crs(epsg=4326)
gdf_wgs['lon'] = gdf_wgs.geometry.centroid.x
gdf_wgs['lat'] = gdf_wgs.geometry.centroid.y

# California approximate bounding box (WGS84)
lon_min, lon_max = -124.48, -114.13
lat_min, lat_max = 32.53, 42.01

gdf_ca = gdf_wgs[
    (gdf_wgs['lon'] >= lon_min) & (gdf_wgs['lon'] <= lon_max) &
    (gdf_wgs['lat'] >= lat_min) & (gdf_wgs['lat'] <= lat_max)
].copy()

# Reproject cropped CA geometries to EPSG:3310 for nicer plotting
gdf = gdf_ca.to_crs(epsg=3310)

# Adoption rate by zip
pivot = adoptions.pivot_table(index='zip_code', columns='year',
                               values='new_installs', aggfunc='sum').fillna(0)
pivot = pivot.cumsum(axis=1)
adopted_2024 = set(pivot[pivot[2024] / 7500 > 0.01].index) if 2024 in pivot.columns else set()

def categorize(zip_code):
    if zip_code in seed_zips:
        return 'Recommended Seed'
    elif zip_code in adopted_2024:
        return 'Already Adopted'
    else:
        return 'Not Yet Adopted'

gdf['category'] = gdf['zip_code'].apply(categorize)

fig, ax = plt.subplots(1, 1, figsize=(18, 22))
colors = {
    'Already Adopted': '#f4a460',
    'Not Yet Adopted': '#e8e8e8',
    'Recommended Seed': '#e63946'
}
for category, color in colors.items():
    gdf[gdf['category'] == category].plot(ax=ax, color=color, linewidth=0.2, edgecolor='white')

seeds_gdf = gdf[gdf['category'] == 'Recommended Seed'].copy()
for _, row in seeds_gdf.iterrows():
    centroid = row.geometry.centroid
    ax.annotate(row['zip_code'],
                xy=(centroid.x, centroid.y),
                fontsize=9, fontweight='bold', color='black',
                ha='center',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

patches = [mpatches.Patch(color=c, label=l) for l, c in colors.items()]
ax.legend(handles=patches, loc='lower left', fontsize=13)
ax.set_title('California Solar Adoption: Recommended Policy Seed Zip Codes',
             fontsize=16, fontweight='bold', pad=20)
bounds = gdf.total_bounds
ax.set_xlim(bounds[0], bounds[2])
ax.set_ylim(bounds[1], bounds[3])
ax.axis('off')
plt.tight_layout()
plt.savefig('seed_map.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved seed_map.png")