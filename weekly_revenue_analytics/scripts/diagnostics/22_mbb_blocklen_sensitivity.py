import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\zhong'c'x'j'x\Desktop\weekly_revenue_analytics")
PANEL_PATH = ROOT / "data" / "processed" /"datasets"/"weekly_panel.parquet"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR /"add"/ "mbb_blocklen_sensitivity.csv"

ALPHA = 0.05
B = 2000
L_LIST = [4, 8, 12]
SEED = 42

def var_cvar(x, alpha=0.05):
    q = np.quantile(x, alpha)
    c = x[x <= q].mean()
    return float(q), float(c)

def moving_block_bootstrap(series, L, B, rng):
    x = np.asarray(series, dtype=float)
    T = len(x)
    n_blocks = int(np.ceil(T / L))
    starts = np.arange(0, T - L + 1)
    out = np.empty((B, T), dtype=float)
    for b in range(B):
        idx = rng.choice(starts, size=n_blocks, replace=True)
        sample = np.concatenate([x[s:s+L] for s in idx])[:T]
        out[b] = sample
    return out

def main():
    df = pd.read_parquet(PANEL_PATH)
    # expected revenue column name: revenue or weekly_revenue; adjust if needed
    if "revenue" in df.columns:
        r = df["revenue"].astype(float).values
    else:
        r = df["weekly_revenue"].astype(float).values

    rng = np.random.default_rng(SEED)

    rows = []
    for L in L_LIST:
        boot = moving_block_bootstrap(r, L=L, B=B, rng=rng)
        vars_, cvars_ = [], []
        for b in range(B):
            v, c = var_cvar(boot[b], ALPHA)
            vars_.append(v); cvars_.append(c)
        vars_ = np.array(vars_, dtype=float)
        cvars_ = np.array(cvars_, dtype=float)
        rows.append({
            "L": L,
            "B": B,
            "VaR_med": float(np.median(vars_)),
            "VaR_p2.5": float(np.quantile(vars_, 0.025)),
            "VaR_p97.5": float(np.quantile(vars_, 0.975)),
            "CVaR_med": float(np.median(cvars_)),
            "CVaR_p2.5": float(np.quantile(cvars_, 0.025)),
            "CVaR_p97.5": float(np.quantile(cvars_, 0.975)),
            "CVaR_interval_width": float(np.quantile(cvars_, 0.975) - np.quantile(cvars_, 0.025)),
        })

    out = pd.DataFrame(rows).sort_values("L")
    # relative width change vs L=8
    base = out.loc[out["L"] == 8, "CVaR_interval_width"].iloc[0]
    out["width_vs_L8_pct"] = (out["CVaR_interval_width"] - base) / abs(base) * 100.0

    out.to_csv(OUT_CSV, index=False)

    print("\n=== MBB block length sensitivity ===")
    print(out.to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")

if __name__ == "__main__":
    main()
