import pandas as pd
import networkx as nx
import numpy as np

# Load everything
adoptions = pd.read_csv('zip_year_adoptions.csv')
edges = pd.read_csv('zip_edges.csv')

edges['zip'] = edges['zip'].astype(str)
edges['neighbor'] = edges['neighbor'].astype(str)
G = nx.from_pandas_edgelist(edges, source='zip', target='neighbor')
all_zips = set(str(z) for z in G.nodes())

HOUSEHOLDS_PER_ZIP = 7500
ADOPTION_THRESHOLD_RATE = 0.01

pivot = adoptions.pivot_table(index='zip_code', columns='year',
                               values='new_installs', aggfunc='sum').fillna(0)
pivot.index = pivot.index.astype(str)
pivot = pivot.cumsum(axis=1)
adoption_rate = pivot / HOUSEHOLDS_PER_ZIP

# Use calibrated stag hunt payoffs from Stage 3
R, S, T, P = 3.797, -0.519, 2.761, 0.140

# Existing seeds (already adopted by 2010)
base_seeds = set(adoption_rate[
    adoption_rate.get(2010, pd.Series(0, index=adoption_rate.index)) > ADOPTION_THRESHOLD_RATE
].index) & all_zips

# Non-adopted zips are candidates for seeding
candidates = all_zips - base_seeds

def run_staghunt_with_seeds(extra_seeds, years=range(2010, 2025)):
    state = {z: 1 if (z in base_seeds or z in extra_seeds) else 0 for z in all_zips}
    for year in years:
        new_state = state.copy()
        for zip_code in all_zips:
            if state[zip_code] == 1:
                continue
            neighbors = [str(n) for n in G.neighbors(zip_code)]
            if len(neighbors) == 0:
                continue
            p = sum(state.get(n, 0) for n in neighbors) / len(neighbors)
            payoff_adopt = p * R + (1 - p) * S
            payoff_wait  = p * T + (1 - p) * P
            if payoff_adopt > payoff_wait:
                new_state[zip_code] = 1
        state = new_state
    return sum(state.values())

# Baseline: no extra seeds
baseline = run_staghunt_with_seeds(set())
print(f"Baseline adoption (no extra seeds): {baseline} zip codes")

# --- GREEDY INFLUENCE MAXIMIZATION ---
BUDGET = 10  # number of zip codes we can seed for free

print(f"\nGreedy search for best {BUDGET} zip codes to seed...\n")

chosen_seeds = set()
for k in range(1, BUDGET + 1):
    best_zip = None
    best_adoption = 0
    
    for candidate in candidates - chosen_seeds:
        trial_seeds = chosen_seeds | {candidate}
        adoption = run_staghunt_with_seeds(trial_seeds)
        if adoption > best_adoption:
            best_adoption = adoption
            best_zip = candidate
    
    chosen_seeds.add(best_zip)
    lift = best_adoption - baseline
    print(f"Seed {k}: zip {best_zip} → total adoption {best_adoption} (+{lift} vs baseline)")

print(f"\nFinal recommended seed set:")
for z in chosen_seeds:
    print(f"  {z}")

# Save results
results = pd.DataFrame({'recommended_seed_zips': list(chosen_seeds)})
results.to_csv('recommended_seeds.csv', index=False)
print("\nSaved to recommended_seeds.csv")