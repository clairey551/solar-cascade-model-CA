import pandas as pd
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# Load data
adoptions = pd.read_csv('zip_year_adoptions.csv')
edges = pd.read_csv('zip_edges.csv')

# Normalize zip code columns to strings (keep 5-digit format to preserve leading zeros)
for col in ['zip', 'neighbor']:
    if col in edges.columns:
        edges[col] = edges[col].astype(str).str.zfill(5)

# Normalize adoptions zip_code column as well
if 'zip_code' in adoptions.columns:
    adoptions['zip_code'] = adoptions['zip_code'].astype(str).str.zfill(5)

# Build network (nodes are strings now)
G = nx.from_pandas_edgelist(edges, source='zip', target='neighbor')
print(f"Network: {G.number_of_nodes()} zip codes, {G.number_of_edges()} edges")

# --- CELLULAR AUTOMATON ---

# We need total households per zip to compute adoption RATE
# For now approximate: assume average 7500 households per zip for cali
HOUSEHOLDS_PER_ZIP = 7500
THRESHOLD = 0.25  # a zip "activates" if >5% of neighbors are adopted

# Get first year each zip crossed 1% adoption as "seed" adoptions
pivot = adoptions.pivot_table(index='zip_code', columns='year', 
                               values='new_installs', aggfunc='sum').fillna(0)
pivot = pivot.cumsum(axis=1)  # cumulative installs over time
adoption_rate = pivot / HOUSEHOLDS_PER_ZIP

# Find which zips had >1% adoption by 2010 (early adopters = seeds)
if 2010 in adoption_rate.columns:
    seeds = set(adoption_rate[adoption_rate[2010] > 0.01].index.astype(str)) # temporarily filtering adoption rate to get the index. inner part "asks a TF question, outer part says give me the parts that say yes"
else:
    seeds = set()

print(f"Seed zip codes (early adopters by 2010): {len(seeds)}")

# Initialize CA state
# Use the graph's node labels directly (they are normalized strings)
all_zips = set(G.nodes())
seeds = seeds & all_zips  # only keep seeds that are actually in the network
state = {z: 1 if z in seeds else 0 for z in all_zips}

# Run simulation 2010-2024
history = {'2010': sum(state.values())} # creates a new dictionary called history with one entry so far: the total number of adopted zip codes in 2010.

for year in range(2011, 2025):
    new_state = state.copy()
    for zip_code in all_zips:
        if state[zip_code] == 1:
            continue  # already adopted
        # neighbors are already strings
        neighbors = list(G.neighbors(zip_code))
        if len(neighbors) == 0:
            continue 
        adopted_neighbors = sum(state.get(n, 0) for n in neighbors)
        fraction = adopted_neighbors / len(neighbors)
        if fraction >= THRESHOLD:
            new_state[zip_code] = 1
    state = new_state
    history[str(year)] = sum(state.values())

# Plot
print("\nAdopted zip codes over time:")
for yr, count in history.items():
    print(f"  {yr}: {count} zip codes")

plt.figure(figsize=(10, 5))
plt.plot(list(history.keys()), list(history.values()), marker='o', color='orange')
plt.title('CA Simulation: Solar Adoption Spreading Across CA Zip Codes')
plt.xlabel('Year')
plt.ylabel('Number of Zip Codes with Solar Adoption')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f'cascade_simulation_threshold_{THRESHOLD}.png')
plt.close()
print(f"Saved plot as cascade_simulation_threshold_{THRESHOLD}.png")

