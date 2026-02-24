import pandas as pd
import networkx as nx
import numpy as np
from scipy.optimize import minimize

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

seeds = set(adoption_rate[
    adoption_rate.get(2010, pd.Series(0, index=adoption_rate.index)) > ADOPTION_THRESHOLD_RATE
].index) & all_zips

# Real curve using 1% rate threshold
real_curve = {}
for year in range(2010, 2020):
    if year in adoption_rate.columns:
        active = set(adoption_rate[adoption_rate[year] > ADOPTION_THRESHOLD_RATE].index.astype(str)) & all_zips
        real_curve[year] = len(active)

print("Real adoption curve (1% threshold):")
for yr, count in real_curve.items():
    print(f"  {yr}: {count} zip codes")

def run_staghunt(params, years=range(2010, 2020)):
    R, S, T, P = params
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
            p = sum(state.get(n, 0) for n in neighbors) / len(neighbors)
            payoff_adopt = p * R + (1 - p) * S
            payoff_wait  = p * T + (1 - p) * P
            if payoff_adopt > payoff_wait:
                new_state[zip_code] = 1
        state = new_state
        history[year] = sum(state.values())
    return history

def error(params):
    R, S, T, P = params
    penalty = 0
    if not (R > T): penalty += 1000
    if not (T > P): penalty += 1000
    if not (P > S): penalty += 1000
    simulated = run_staghunt(params)
    total_error = sum((simulated.get(yr, 0) - real_curve[yr])**2 for yr in real_curve)
    return total_error + penalty

print("\nCalibrating stag hunt (20 random restarts)...")
best_result = None
for i in range(20):
    x0 = [np.random.uniform(3,8), np.random.uniform(-2,0),
          np.random.uniform(1,3), np.random.uniform(-0.5, 0.5)]
    res = minimize(error, x0, method='Nelder-Mead',
                   options={'maxiter': 5000, 'xatol': 0.01, 'fatol': 1.0})
    if best_result is None or res.fun < best_result.fun:
        best_result = res
    print(f"  Run {i+1}/20 — error: {res.fun:.2f}")

R, S, T, P = best_result.x
print(f"\nOptimal payoff matrix:")
print(f"  R (both adopt):            {R:.3f}")
print(f"  S (you adopt, alone):      {S:.3f}")
print(f"  T (you wait, others adopt):{T:.3f}")
print(f"  P (nobody adopts):         {P:.3f}")
print(f"  Training error: {best_result.fun:.2f}")

# Validate
print("\nValidating on test set (2020-2024)...")
test_sim = run_staghunt(best_result.x, years=range(2010, 2025))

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