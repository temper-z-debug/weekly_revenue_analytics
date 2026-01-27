import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# SciPy 用于 Gamma/Normal 的 pdf/cdf/ppf（强烈建议装）
import scipy.stats as st

ROOT = Path(r"/")
PANEL_PATH = ROOT / "data" / "processed" / "weekly_panel.parquet"
FIG_DIR = ROOT / "reports" / "figures"
OUT_DIR = ROOT / "data" / "processed"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
N_SIM = 50_000
SEED = 42

def fit_marginals(g: pd.DataFrame):
    # Orders ~ Normal(mu, sigma) truncated at 0
    O = g["orders"].astype(float).values
    mu_O = float(np.mean(O))
    sd_O = float(np.std(O, ddof=1))

    # AOV ~ Gamma(k, theta) by method-of-moments
    A = g["aov"].astype(float).values
    mean_A = float(np.mean(A))
    var_A = float(np.var(A, ddof=1))
    k = (mean_A ** 2) / var_A
    theta = var_A / mean_A
    return mu_O, sd_O, k, theta

def var_cvar(x: np.ndarray, alpha=0.05):
    x = np.asarray(x)
    q = np.quantile(x, alpha)
    cvar = x[x <= q].mean()
    return float(q), float(cvar)

def main():
    g = pd.read_parquet(PANEL_PATH).sort_values("week_start").reset_index(drop=True)

    mu_O, sd_O, k, theta = fit_marginals(g)

    rng = np.random.default_rng(SEED)

    # sample orders
    O_sim = rng.normal(mu_O, sd_O, size=N_SIM)
    O_sim = np.clip(O_sim, 0, None)

    # sample aov
    A_sim = rng.gamma(shape=k, scale=theta, size=N_SIM)

    R_sim = O_sim * A_sim

    v, cv = var_cvar(R_sim, ALPHA)

    # 保存参数与风险指标
    params = pd.DataFrame([{
        "mu_orders": mu_O,
        "sd_orders": sd_O,
        "gamma_k_aov": k,
        "gamma_theta_aov": theta,
        "N_sim": N_SIM,
        "VaR_alpha": ALPHA,
        "VaR": v,
        "CVaR": cv,
        "seed": SEED
    }])
    params.to_csv(OUT_DIR / "uq_params_fig09.csv", index=False)
    print("Saved:", OUT_DIR / "uq_params_fig09.csv")

    # ====== PLOT (one figure, 2x2 panels) ======
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    # (1) Revenue histogram
    ax = axes[0, 0]
    ax.hist(R_sim, bins=40, density=True)
    ax.axvline(v, linestyle="--")
    ax.set_title(f"Revenue distribution (N={N_SIM})")
    ax.set_xlabel("Simulated revenue")
    ax.set_ylabel("Density")

    # (2) Revenue CDF
    ax = axes[0, 1]
    xs = np.sort(R_sim)
    ps = np.linspace(0, 1, len(xs), endpoint=True)
    ax.plot(xs, ps)
    ax.axhline(ALPHA, linestyle="--")
    ax.axvline(v, linestyle="--")
    ax.set_title(f"Revenue CDF (VaR@{ALPHA:.2f}={v:,.0f})")
    ax.set_xlabel("Simulated revenue")
    ax.set_ylabel("CDF")

    # (3) Orders marginal: hist + fitted pdf
    ax = axes[1, 0]
    O = g["orders"].astype(float).values
    ax.hist(O, bins=25, density=True)
    grid = np.linspace(max(0, O.min()), O.max(), 200)
    ax.plot(grid, st.norm.pdf(grid, loc=mu_O, scale=sd_O))
    ax.set_title("Orders marginal (Normal fit)")
    ax.set_xlabel("Orders")
    ax.set_ylabel("Density")

    # (4) AOV marginal: hist + fitted pdf
    ax = axes[1, 1]
    A = g["aov"].astype(float).values
    ax.hist(A, bins=25, density=True)
    grid = np.linspace(max(0, A.min()), A.max(), 200)
    ax.plot(grid, st.gamma.pdf(grid, a=k, scale=theta))
    ax.set_title("AOV marginal (Gamma fit)")
    ax.set_xlabel("AOV")
    ax.set_ylabel("Density")

    fig.suptitle("Fig09 - Monte Carlo Uncertainty Propagation (Orders × AOV → Revenue)", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig09.png", dpi=200, bbox_inches="tight")
    plt.close()

    print("Saved:", FIG_DIR / "fig09.png")
    print(f"VaR@{ALPHA:.2f}={v:,.2f}  CVaR@{ALPHA:.2f}={cv:,.2f}")

if __name__ == "__main__":
    main()
