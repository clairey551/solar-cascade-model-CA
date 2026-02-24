import pandas as pd
import networkx as nx
import numpy as np

# Load everything
adoptions = pd.read_csv('zip_year_adoptions.csv')
edges = pd.read_csv('zip_edges.csv')
income = pd.read_csv('zip_income.csv')

edges['zip'] = edges['zip'].astype(str)
edges['neighbor'] = edges['neighbor'].astype(str)
income['zip_code'] = income['zip_code'].astype(str)

G = nx.from_pandas_edgelist(edges, source='zip', target='neighbor')
all_zips = set(str(z) for z in G.nodes())

HOUSEHOLDS_PER_ZIP = 7500
ADOPTION_THRESHOLD_RATE = 0.01
R, S, T, P = 3.797, -0.519, 2.761, 0.140

pivot = adoptions.pivot_table(index='zip_code', columns='year',
                               values='new_installs', aggfunc='sum').fillna(0)
pivot.index = pivot.index.astype(str)
pivot = pivot.cumsum(axis=1)
adoption_rate = pivot / HOUSEHOLDS_PER_ZIP

base_seeds = set(adoption_rate[
    adoption_rate.get(2010, pd.Series(0, index=adoption_rate.index)) > ADOPTION_THRESHOLD_RATE
].index) & all_zips

candidates = all_zips - base_seeds

# Define low income: below 80% of state median (HUD standard)
state_median = income['median_income'].median()
low_income_threshold = 0.80 * state_median
low_income_zips = set(income[income['median_income'] < low_income_threshold]['zip_code'])
low_income_candidates = candidates & low_income_zips

print(f"State median income: ${state_median:,.0f}")
print(f"Low-income threshold (80%): ${low_income_threshold:,.0f}")
print(f"Low-income candidate zips: {len(low_income_candidates)}")
print(f"All candidate zips: {len(candidates)}")

def run_staghunt(extra_seeds, years=range(2010, 2025)):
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
            if p * R + (1-p) * S > p * T + (1-p) * P:
                new_state[zip_code] = 1
        state = new_state
    return sum(state.values())

BUDGET = 10
EQUITY_MIN = 5  # at least 5 of 10 seeds must be low-income

# --- UNCONSTRAINED (already have this but rerun for comparison) ---
print(f"\nRunning unconstrained influence maximization (budget={BUDGET})...")
unconstrained_seeds = set()
for k in range(1, BUDGET + 1):
    best_zip, best_val = None, 0
    for c in candidates - unconstrained_seeds:
        val = run_staghunt(unconstrained_seeds | {c})
        if val > best_val:
            best_val, best_zip = val, c
    unconstrained_seeds.add(best_zip)
    print(f"  Seed {k}: {best_zip} → {best_val} total (+{best_val - run_staghunt(set())} vs baseline)")

unconstrained_total = run_staghunt(unconstrained_seeds)

# --- EQUITY CONSTRAINED ---
print(f"\nRunning equity-constrained influence maximization")
print(f"(at least {EQUITY_MIN} of {BUDGET} seeds must be low-income zips)...")

equity_seeds = set()
low_income_chosen = 0

for k in range(1, BUDGET + 1):
    slots_remaining = BUDGET - k + 1
    low_income_needed = max(0, EQUITY_MIN - low_income_chosen)
    
    # If we MUST pick low income to meet quota
    if low_income_needed >= slots_remaining:
        pool = low_income_candidates - equity_seeds
    else:
        pool = candidates - equity_seeds

    best_zip, best_val = None, 0
    for c in pool:
        val = run_staghunt(equity_seeds | {c})
        if val > best_val:
            best_val, best_zip = val, c

    equity_seeds.add(best_zip)
    if best_zip in low_income_zips:
        low_income_chosen += 1
    is_li = "✓ low-income" if best_zip in low_income_zips else "  "
    print(f"  Seed {k}: {best_zip} {is_li} → {best_val} total")

equity_total = run_staghunt(equity_seeds)

# --- COMPARISON ---
baseline = run_staghunt(set())
print(f"\n{'='*50}")
print(f"Baseline (no seeds):          {baseline} zip codes")
print(f"Unconstrained result:         {unconstrained_total} zip codes (+{unconstrained_total - baseline})")
print(f"Equity-constrained result:    {equity_total} zip codes (+{equity_total - baseline})")
print(f"Cost of equity:               {unconstrained_total - equity_total} zip codes")
print(f"Low-income zips reached (equity): {sum(1 for z in equity_seeds if z in low_income_zips)}/{BUDGET}")
print(f"{'='*50}")

# Save both seed sets
pd.DataFrame({'unconstrained_seeds': list(unconstrained_seeds)}).to_csv('seeds_unconstrained.csv', index=False)
pd.DataFrame({'equity_seeds': list(equity_seeds)}).to_csv('seeds_equity.csv', index=False)
print("\nSaved seeds_unconstrained.csv and seeds_equity.csv")