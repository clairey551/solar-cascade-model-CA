import pandas as pd
import networkx as nx
import numpy as np
from scipy.optimize import minimize_scalar

adoptions = pd.read_csv('zip_year_adoptions.csv')
edges = pd.read_csv('zip_edges.csv')

edges['zip'] = edges['zip'].astype(str)
edges['neighbor'] = edges['neighbor'].astype(str)
G = nx.from_pandas_edgelist(edges, source='zip', target='neighbor')
all_zips = set(str(z) for z in G.nodes())

HOUSEHOLDS_PER_ZIP = 7500
ADOPTION_THRESHOLD_RATE = 0.01  # 1% of households = "meaningfully adopted"

pivot = adoptions.pivot_table(index='zip_code', columns='year',
                               values='new_installs', aggfunc='sum').fillna(0)
pivot.index = pivot.index.astype(str)
pivot = pivot.cumsum(axis=1)
adoption_rate = pivot / HOUSEHOLDS_PER_ZIP

# Seeds: zips with >1% adoption rate by 2010
seeds = set(adoption_rate[
    adoption_rate.get(2010, pd.Series(0, index=adoption_rate.index)) > ADOPTION_THRESHOLD_RATE
].index) & all_zips

# Real curve: zip codes exceeding 1% adoption rate each year
real_curve = {}
for year in range(2010, 2020):
    if year in adoption_rate.columns:
        active = set(adoption_rate[adoption_rate[year] > ADOPTION_THRESHOLD_RATE].index.astype(str)) & all_zips
        real_curve[year] = len(active)

print("Real adoption curve (training set 2010-2019):")
for yr, count in real_curve.items():
    print(f"  {yr}: {count} zip codes above 1% adoption rate")

def run_simulation(threshold, years=range(2010, 2020)):
    state = {z: 1 if z in seeds else 0 for z in all_zips}
    history = {}
    for year in years:
        new_state = state.copy()
        for zip_code in all_zips:
            if state[zip_code] == 1:
                continue
            neighbors = [str(n) for n in G.neighbors(zip_code)]
            if len(neighbors) == 0:
                continue
            fraction = sum(state.get(n, 0) for n in neighbors) / len(neighbors)
            if fraction >= threshold:
                new_state[zip_code] = 1
        state = new_state
        history[year] = sum(state.values())
    return history

def error(threshold):
    simulated = run_simulation(threshold)
    return sum((simulated.get(yr, 0) - real_curve[yr])**2 for yr in real_curve)

print("\nCalibrating threshold...")
result = minimize_scalar(error, bounds=(0.01, 0.99), method='bounded')
best_threshold = result.x
print(f"Optimal threshold: {best_threshold:.4f}")
print(f"Training error: {result.fun:.2f}")

# Validate on test set
print("\nValidating on test set (2020-2024)...")
test_sim = run_simulation(best_threshold, years=range(2010, 2025))

real_test = {}
for year in range(2020, 2025):
    if year in adoption_rate.columns:
        active = set(adoption_rate[adoption_rate[year] > ADOPTION_THRESHOLD_RATE].index.astype(str)) & all_zips
        real_test[year] = len(active)

print(f"\n{'Year':<8} {'Simulated':<12} {'Real':<12} {'Error':<10}")
for year in range(2010, 2025):
    sim = test_sim.get(year, 0)
    real = real_test.get(year, real_curve.get(year, 0))
    flag = " ← test" if year >= 2020 else ""
    print(f"{year:<8} {sim:<12} {real:<12} {abs(sim-real):<10}{flag}")