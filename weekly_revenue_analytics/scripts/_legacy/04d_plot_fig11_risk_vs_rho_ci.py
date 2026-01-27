import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import scipy.stats as st

ROOT = Path(r"/")
PANEL_PATH = ROOT / "data" / "processed" / "weekly_panel.parquet"
FIG_DIR = ROOT / "reports" / "figures"
OUT_DIR = ROOT / "data" / "processed"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SIM = 50_000
ALPHA = 0.05
N_REP = 5

RHO_GRID = [-0.3, 0.0, 0.3, 0.6, 0.9]  # 你可改

def fit_marginals(g: pd.DataFrame):
    O = g["orders"].astype(float).values
    mu_O = float(np.mean(O))
    sd_O = float(np.std(O, ddof=1))

    A = g["aov"].astype(float).values
    mean_A = float(np.mean(A))
    var_A = float(np.var(A, ddof=1))
    k = (mean_A ** 2) / var_A
    theta = var_A / mean_A
    return mu_O, sd_O, k, theta

def var_cvar(x: np.ndarray, alpha=0.05):
    q = np.quantile(x, alpha)
    cvar = x[x <= q].mean()
    return float(q), float(cvar)

def simulate_revenue_gaussian_copula(rng, rho, mu_O, sd_O, k, theta, n=N_SIM):
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    x = z1
    y = rho * z1 + np.sqrt(max(1e-12, 1 - rho**2)) * z2

    u = st.norm.cdf(x)
    v = st.norm.cdf(y)

    orders = st.norm.ppf(u, loc=mu_O, scale=sd_O)
    orders = np.clip(orders, 0, None)
    aov = st.gamma.ppf(v, a=k, scale=theta)

    return orders * aov

def mean_ci(vals):
    vals = np.asarray(vals, dtype=float)
    m = float(vals.mean())
    se = float(vals.std(ddof=1) / np.sqrt(len(vals)))
    lo = m - 1.96 * se
    hi = m + 1.96 * se
    return m, lo, hi

def main():
    g = pd.read_parquet(PANEL_PATH).sort_values("week_start").reset_index(drop=True)
    mu_O, sd_O, k, theta = fit_marginals(g)

    rows = []
    for rho in RHO_GRID:
        var_list = []
        cvar_list = []
        for rep in range(N_REP):
            rng = np.random.default_rng(1000 + rep)
            R = simulate_revenue_gaussian_copula(rng, rho, mu_O, sd_O, k, theta, n=N_SIM)
            v, cv = var_cvar(R, ALPHA)
            var_list.append(v)
            cvar_list.append(cv)

        v_m, v_lo, v_hi = mean_ci(var_list)
        cv_m, cv_lo, cv_hi = mean_ci(cvar_list)

        rows.append({
            "rho": rho,
            "VaR_mean": v_m, "VaR_lo": v_lo, "VaR_hi": v_hi,
            "CVaR_mean": cv_m, "CVaR_lo": cv_lo, "CVaR_hi": cv_hi,
            "VaR_rep": var_list,
            "CVaR_rep": cvar_list
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "copula_risk_ci_fig11.csv", index=False)
    print("Saved:", OUT_DIR / "copula_risk_ci_fig11.csv")

    # plot
    fig, ax = plt.subplots(figsize=(11, 6))

    x = df["rho"].values
    y1 = df["VaR_mean"].values
    y1err = np.vstack([y1 - df["VaR_lo"].values, df["VaR_hi"].values - y1])

    y2 = df["CVaR_mean"].values
    y2err = np.vstack([y2 - df["CVaR_lo"].values, df["CVaR_hi"].values - y2])

    ax.errorbar(x, y1, yerr=y1err, fmt="-o", capsize=3, label=f"VaR@{ALPHA:.2f}")
    ax.errorbar(x, y2, yerr=y2err, fmt="-o", capsize=3, label=f"CVaR@{ALPHA:.2f}")

    ax.set_title(f"Fig11 - Robustness: VaR/CVaR vs rho (mean ± 95% CI, n_rep={N_REP})")
    ax.set_xlabel("Copula correlation (rho)")
    ax.set_ylabel("Revenue risk metric")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig11.png", dpi=200, bbox_inches="tight")
    plt.close()

    print("Saved:", FIG_DIR / "fig11.png")

if __name__ == "__main__":
    main()
