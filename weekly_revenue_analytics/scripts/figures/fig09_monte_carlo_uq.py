from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "data").exists() and (p / "scripts").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root (expected data/ and scripts/ as siblings).")


try:
    import scipy.stats as st  # type: ignore
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False
    st = None


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = find_project_root(THIS_FILE)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASETS_DIR = PROCESSED_DIR / "datasets"
PARAMS_DIR = PROCESSED_DIR / "params"
SIM_DIR = PROCESSED_DIR / "sim"
AUDITS_DIR = PROCESSED_DIR / "audits"
OUTPUTS_DIR = PROCESSED_DIR / "outputs"   # optional: not used here but kept consistent with layout

for d in [DATASETS_DIR, PARAMS_DIR, SIM_DIR, AUDITS_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

IN_PANEL_PARQUET = DATASETS_DIR / "weekly_panel.parquet"
IN_PANEL_CSV = DATASETS_DIR / "weekly_panel.csv"

FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUT_FIG = FIG_DIR / "fig09.png"
OUT_PARAMS_JSON = PARAMS_DIR / "fig09_uq_params.json"
OUT_SIM_SUMMARY = SIM_DIR / "fig09_revenue_sim_summary.csv"
OUT_AUDIT = AUDITS_DIR / "fig09_risk_metrics.json"

# ---- Config (report-aligned defaults) ----
SEED = 42
N_SIM = 50_000
ALPHA = 0.05


def load_weekly_panel() -> pd.DataFrame:
    if IN_PANEL_PARQUET.exists():
        try:
            return pd.read_parquet(IN_PANEL_PARQUET)
        except Exception as e:
            print(f"[WARN] Failed to read parquet ({type(e).__name__}: {e}). Falling back to CSV.")

    if IN_PANEL_CSV.exists():
        df = pd.read_csv(IN_PANEL_CSV, encoding="utf-8-sig")
        df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
        return df

    raise FileNotFoundError(
        "Weekly panel not found. Expected one of:\n"
        f"  - {IN_PANEL_PARQUET}\n"
        f"  - {IN_PANEL_CSV}\n"
        "Please run ETL first."
    )


def fit_orders_normal_params(orders: np.ndarray) -> tuple[float, float]:
    mu = float(np.mean(orders))
    sd = float(np.std(orders, ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Orders std is non-positive; cannot fit Normal parameters.")
    return mu, sd


def fit_aov_gamma_params(aov: np.ndarray) -> tuple[float, float]:
    """
    Gamma(k, theta) method-of-moments:
      mean = k*theta
      var  = k*theta^2
      => k = mean^2/var, theta = var/mean
    """
    m = float(np.mean(aov))
    v = float(np.var(aov, ddof=1))
    if not np.isfinite(m) or m <= 0:
        raise ValueError("AOV mean is non-positive; cannot fit Gamma.")
    if not np.isfinite(v) or v <= 0:
        raise ValueError("AOV variance is non-positive; cannot fit Gamma.")
    k = (m * m) / v
    theta = v / m
    return float(k), float(theta)


def var_cvar_from_samples(x: np.ndarray, alpha: float) -> tuple[float, float]:
    q = float(np.quantile(x, alpha))
    tail = x[x <= q]
    cvar = float(np.mean(tail)) if tail.size > 0 else q
    return q, cvar


def write_sim_summary(R_sim: np.ndarray, O_sim: np.ndarray, A_sim: np.ndarray) -> None:
    def q(x, p):
        return float(np.quantile(x, p))

    summary = pd.DataFrame(
        [
            {
                "series": "revenue_sim",
                "n": int(len(R_sim)),
                "mean": float(np.mean(R_sim)),
                "std": float(np.std(R_sim, ddof=1)),
                "p01": q(R_sim, 0.01),
                "p05": q(R_sim, 0.05),
                "p50": q(R_sim, 0.50),
                "p95": q(R_sim, 0.95),
                "p99": q(R_sim, 0.99),
            },
            {
                "series": "orders_sim",
                "n": int(len(O_sim)),
                "mean": float(np.mean(O_sim)),
                "std": float(np.std(O_sim, ddof=1)),
                "p01": q(O_sim, 0.01),
                "p05": q(O_sim, 0.05),
                "p50": q(O_sim, 0.50),
                "p95": q(O_sim, 0.95),
                "p99": q(O_sim, 0.99),
            },
            {
                "series": "aov_sim",
                "n": int(len(A_sim)),
                "mean": float(np.mean(A_sim)),
                "std": float(np.std(A_sim, ddof=1)),
                "p01": q(A_sim, 0.01),
                "p05": q(A_sim, 0.05),
                "p50": q(A_sim, 0.50),
                "p95": q(A_sim, 0.95),
                "p99": q(A_sim, 0.99),
            },
        ]
    )
    summary.to_csv(OUT_SIM_SUMMARY, index=False, encoding="utf-8-sig")
    print(f"[Write] {OUT_SIM_SUMMARY}")


def main() -> None:
    print("=" * 80)
    print("Figure: Fig09 (Monte Carlo Uncertainty Propagation)")
    print(f"Input: {IN_PANEL_PARQUET} (fallback {IN_PANEL_CSV})")
    print(f"Output fig: {OUT_FIG}")
    print(f"Params: {OUT_PARAMS_JSON}")
    print(f"Sim summary: {OUT_SIM_SUMMARY}")
    print(f"Audits: {OUT_AUDIT}")
    print("=" * 80)

    df = load_weekly_panel()
    required = ["orders", "aov"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"weekly_panel missing required columns: {missing}")

    d = df.copy()

    orders = pd.to_numeric(d["orders"], errors="coerce").dropna().astype(float).values
    orders = orders[np.isfinite(orders)]

    aov = pd.to_numeric(d["aov"], errors="coerce").dropna().astype(float).values
    aov = aov[np.isfinite(aov)]
    aov = aov[aov > 0]  # Gamma requires positive support

    mu_O, sd_O = fit_orders_normal_params(orders)
    k_A, theta_A = fit_aov_gamma_params(aov)

    rng = np.random.default_rng(SEED)

    # Orders ~ Normal(mu, sd), clipped at 0
    O_sim = rng.normal(loc=mu_O, scale=sd_O, size=N_SIM)
    O_sim = np.clip(O_sim, 0.0, None)

    # AOV ~ Gamma(k, theta)
    A_sim = rng.gamma(shape=k_A, scale=theta_A, size=N_SIM)

    # Revenue = Orders * AOV
    R_sim = O_sim * A_sim

    v, cv = var_cvar_from_samples(R_sim, ALPHA)

    # ---- params (shared across Fig10/Fig11) ----
    params = {
        "seed": SEED,
        "N_sim": N_SIM,
        "alpha": ALPHA,
        "orders_fit": {
            "distribution": "Normal(mu, sd) clipped at 0",
            "mu": mu_O,
            "sd": sd_O,
            "n_obs": int(len(orders)),
        },
        "aov_fit": {
            "distribution": "Gamma(k, theta)",
            "k": k_A,
            "theta": theta_A,
            "n_obs": int(len(aov)),
        },
        "risk_metrics_on_R_sim": {
            "VaR": float(v),
            "CVaR": float(cv),
        },
        "scipy_available_for_pdf_overlay": HAS_SCIPY,
        "notes": [
            "VaR/CVaR computed from simulated revenue samples (left-tail).",
            "Orders draws are clipped at 0 to enforce non-negativity.",
        ],
    }
    OUT_PARAMS_JSON.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {OUT_PARAMS_JSON}")

    # ---- audits (evidence trail) ----
    audit = {
        "alpha": ALPHA,
        "seed": SEED,
        "n_sim": N_SIM,
        "VaR": float(v),
        "CVaR": float(cv),
        "marginals": {
            "orders": {"dist": "Normal clipped at 0", "mu": mu_O, "sd": sd_O, "n_obs": int(len(orders))},
            "aov": {"dist": "Gamma", "k": k_A, "theta": theta_A, "n_obs": int(len(aov))},
        },
        "artifact_links": {
            "params_json": str(OUT_PARAMS_JSON),
            "sim_summary_csv": str(OUT_SIM_SUMMARY),
            "figure_png": str(OUT_FIG),
        },
    }
    OUT_AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {OUT_AUDIT}")

    write_sim_summary(R_sim=R_sim, O_sim=O_sim, A_sim=A_sim)

    # ---- Plot (2x2) ----
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    ax = axes[0, 0]
    ax.hist(R_sim, bins=40, density=True)
    ax.axvline(v, linestyle="--")
    ax.set_title(f"Revenue distribution (N={N_SIM:,})")
    ax.set_xlabel("Simulated revenue")
    ax.set_ylabel("Density")

    ax = axes[0, 1]
    xs = np.sort(R_sim)
    ps = np.linspace(0, 1, len(xs), endpoint=True)
    ax.plot(xs, ps)
    ax.axvline(v, linestyle="--")
    ax.axhline(ALPHA, linestyle="--")
    ax.set_title(f"Revenue CDF with VaR@{ALPHA:.2f}")
    ax.set_xlabel("Simulated revenue")
    ax.set_ylabel("CDF")

    ax = axes[1, 0]
    ax.hist(O_sim, bins=40, density=True)
    if HAS_SCIPY:
        grid = np.linspace(0, np.percentile(O_sim, 99.5), 400)
        pdf = st.norm.pdf(grid, loc=mu_O, scale=sd_O)
        ax.plot(grid, pdf)
    ax.set_title("Orders marginal (Normal fit, clipped at 0)")
    ax.set_xlabel("Orders")
    ax.set_ylabel("Density")

    ax = axes[1, 1]
    ax.hist(A_sim, bins=40, density=True)
    if HAS_SCIPY:
        grid = np.linspace(0, np.percentile(A_sim, 99.5), 400)
        pdf = st.gamma.pdf(grid, a=k_A, scale=theta_A)
        ax.plot(grid, pdf)
    ax.set_title("AOV marginal (Gamma fit)")
    ax.set_xlabel("AOV")
    ax.set_ylabel("Density")

    fig.suptitle("Fig09 - Monte Carlo UQ (Orders × AOV → Revenue)", y=1.02)

    # tight_layout is safe here (no inset axes), keep it
    plt.tight_layout()
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"[Write] {OUT_FIG}")
    print(f"[Fig09] VaR@{ALPHA:.2f} = {v:,.2f} ; CVaR@{ALPHA:.2f} = {cv:,.2f}")
    if not HAS_SCIPY:
        print("[WARN] SciPy not available. PDF overlays skipped (histograms still valid).")
    print("\n[OK] Fig09 completed.")


if __name__ == "__main__":
    main()
