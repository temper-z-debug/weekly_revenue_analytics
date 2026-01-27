import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

ROOT = Path(r"C:\Users\zhong'c'x'j'x\Desktop\weekly_revenue_analytics")
PANEL_PATH = ROOT / "data" / "processed" /"datasets"/"weekly_panel.parquet"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR /"add"/ "mc_convergence_ngrid.csv"

ALPHA = 0.05
N_GRID = [10_000, 20_000, 50_000, 100_000]
SEED = 123

def var_cvar(samples, alpha=0.05):
    q = np.quantile(samples, alpha)
    c = samples[samples <= q].mean()
    return float(q), float(c)

def fit_orders_negbin_mom(x):
    x = np.asarray(x, dtype=float)
    mu = x.mean()
    var = x.var(ddof=1)
    if var <= mu + 1e-9:
        r = 1e6
    else:
        r = mu**2 / (var - mu)
    p = r / (r + mu)
    return r, p

def fit_aov_lognormal(x):
    s, loc, scale = stats.lognorm.fit(x, floc=0)
    return s, scale

def main():
    df = pd.read_parquet(PANEL_PATH)
    orders = df["orders"].astype(int).values
    aov = df["aov"].astype(float).values
    aov = aov[np.isfinite(aov)]
    aov = aov[aov > 0]

    r, p = fit_orders_negbin_mom(orders)
    s, scale = fit_aov_lognormal(aov)

    rng = np.random.default_rng(SEED)
    rows = []
    for N in N_GRID:
        # i.i.d baseline MC: independent marginals (or set rho=0)
        o = stats.nbinom.rvs(n=r, p=p, size=N, random_state=rng).astype(float)
        a = stats.lognorm.rvs(s=s, loc=0, scale=scale, size=N, random_state=rng).astype(float)
        rev = o * a
        v, c = var_cvar(rev, ALPHA)
        rows.append({"N": N, "VaR_0.05": v, "CVaR_0.05": c})

    out = pd.DataFrame(rows).sort_values("N")
    # compare to largest N
    v_ref = out.loc[out["N"] == max(N_GRID), "VaR_0.05"].iloc[0]
    c_ref = out.loc[out["N"] == max(N_GRID), "CVaR_0.05"].iloc[0]
    out["VaR_diff_vs_max_pct"] = (out["VaR_0.05"] - v_ref) / abs(v_ref) * 100.0
    out["CVaR_diff_vs_max_pct"] = (out["CVaR_0.05"] - c_ref) / abs(c_ref) * 100.0

    out.to_csv(OUT_CSV, index=False)

    print("\n=== MC convergence N-grid ===")
    print(out.to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")

if __name__ == "__main__":
    main()
