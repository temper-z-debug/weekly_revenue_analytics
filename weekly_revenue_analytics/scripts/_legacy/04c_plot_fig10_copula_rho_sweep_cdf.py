import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import scipy.stats as st
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = Path(r"/")
PANEL_PATH = ROOT / "data" / "processed" / "weekly_panel.parquet"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_SIM = 50_000
SEED = 123

RHO_GRID = [-0.3, 0.0, 0.3, 0.6, 0.9]  # 你可改
TAIL_P = 0.10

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

def simulate_revenue_gaussian_copula(rng, rho, mu_O, sd_O, k, theta, n=N_SIM):
    # correlated normals
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    x = z1
    y = rho * z1 + np.sqrt(max(1e-12, 1 - rho**2)) * z2

    # map to uniform via Normal CDF
    u = st.norm.cdf(x)
    v = st.norm.cdf(y)

    # inverse CDF to marginals
    orders = st.norm.ppf(u, loc=mu_O, scale=sd_O)
    orders = np.clip(orders, 0, None)
    aov = st.gamma.ppf(v, a=k, scale=theta)

    return orders * aov

def plot_cdf(ax, data, label):
    xs = np.sort(data)
    ps = np.linspace(0, 1, len(xs), endpoint=True)
    ax.plot(xs, ps, label=label)
    return xs, ps

def main():
    g = pd.read_parquet(PANEL_PATH).sort_values("week_start").reset_index(drop=True)
    mu_O, sd_O, k, theta = fit_marginals(g)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax_in = inset_axes(ax, width="40%", height="40%", loc="lower right")

    rng = np.random.default_rng(SEED)

    for rho in RHO_GRID:
        R = simulate_revenue_gaussian_copula(rng, rho, mu_O, sd_O, k, theta, n=N_SIM)
        plot_cdf(ax, R, label=f"rho={rho:.1f}")

        # tail inset
        xs = np.sort(R)
        ps = np.linspace(0, 1, len(xs), endpoint=True)
        mask = ps <= TAIL_P
        ax_in.plot(xs[mask], ps[mask])

    ax.set_title("Fig10 - Copula Dependence Stress Test: Revenue CDF (rho sweep)")
    ax.set_xlabel("Simulated revenue")
    ax.set_ylabel("CDF")
    ax.legend(ncol=2, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.25)

    ax_in.set_title(f"Left tail (p ≤ {TAIL_P:.2f})", fontsize=9)
    ax_in.set_xlabel("Revenue", fontsize=8)
    ax_in.set_ylabel("CDF", fontsize=8)
    ax_in.tick_params(axis="both", labelsize=8)
    ax_in.grid(True, linestyle="--", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig10.png", dpi=200, bbox_inches="tight")
    plt.close()

    print("Saved:", FIG_DIR / "fig10.png")

if __name__ == "__main__":
    main()
