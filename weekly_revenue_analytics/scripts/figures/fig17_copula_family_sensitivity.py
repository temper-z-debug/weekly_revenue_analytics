# -*- coding: utf-8 -*-
"""
Fig17: Tail-risk sensitivity to copula family (Gaussian vs t-copula) under rho-sweep

Output:
  figures/fig17.png
  data/processed/audits/audit_fig17_copula_family_sensitivity.json

Run:
  python scripts/17_copula_family_sensitivity.py
  python scripts/17_copula_family_sensitivity.py --n 60000 --seed 43 --alpha 0.05 --nu 4 --rho_steps 7

Note:
  - t-copula requires SciPy. If SciPy is absent, script will stop with a clear error.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# SciPy required for t-copula + CDF/PPF
try:
    from scipy.stats import truncnorm as sp_truncnorm, lognorm as sp_lognorm, norm as sp_norm, t as sp_t, chi2 as sp_chi2
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False
    sp_truncnorm = None
    sp_lognorm = None
    sp_norm = None
    sp_t = None
    sp_chi2 = None


# -------------------------
# Project paths
# -------------------------
def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "data").exists() and (p / "scripts").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root (expected data/ and scripts/ as siblings).")


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = find_project_root(THIS_FILE)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASETS_DIR = PROCESSED_DIR / "datasets"
AUDITS_DIR = PROCESSED_DIR / "audits"
FIG_DIR = PROJECT_ROOT / "figures"

DATASETS_DIR.mkdir(parents=True, exist_ok=True)
AUDITS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

IN_PANEL_PARQUET = DATASETS_DIR / "weekly_panel.parquet"

OUT_FIG17 = FIG_DIR / "fig17.png"
OUT_AUDIT = AUDITS_DIR / "audit_fig17_copula_family_sensitivity.json"


# -------------------------
# Utilities
# -------------------------
def _infer_col(df: pd.DataFrame, keywords: Tuple[str, ...]) -> str:
    cols = list(df.columns)
    lower = {c: str(c).lower() for c in cols}
    for k in keywords:
        for c in cols:
            if lower[c] == k:
                return c
    for k in keywords:
        for c in cols:
            if k in lower[c]:
                return c
    raise KeyError(f"Cannot infer column using keywords={keywords}. Available cols={cols}")


def compute_var_cvar(x: np.ndarray, alpha: float) -> Tuple[float, float]:
    var = float(np.quantile(x, alpha))
    tail = x[x <= var]
    cvar = float(np.mean(tail)) if tail.size > 0 else var
    return var, cvar


# -------------------------
# Marginal fitting (baseline families)
# -------------------------
@dataclass
class OrdersTruncNormParams:
    mu: float
    sigma: float


@dataclass
class AOVLognormalParams:
    mu_log: float
    sigma_log: float


def fit_orders_truncnorm(o: np.ndarray) -> OrdersTruncNormParams:
    o = o[np.isfinite(o)]
    o = o[o >= 0]
    mu = float(np.mean(o))
    sigma = float(np.std(o, ddof=1)) if o.size >= 2 else 1.0
    sigma = max(sigma, 1e-9)
    return OrdersTruncNormParams(mu=mu, sigma=sigma)


def fit_aov_lognormal(a: np.ndarray) -> AOVLognormalParams:
    a = a[np.isfinite(a)]
    a = a[a > 0]
    loga = np.log(a)
    mu_log = float(np.mean(loga))
    sigma_log = float(np.std(loga, ddof=1)) if loga.size >= 2 else 1.0
    sigma_log = max(sigma_log, 1e-9)
    return AOVLognormalParams(mu_log=mu_log, sigma_log=sigma_log)


def inv_cdf_orders_truncnorm(u: np.ndarray, params: OrdersTruncNormParams) -> np.ndarray:
    u = np.clip(u, 1e-12, 1 - 1e-12)
    mu, sigma = params.mu, params.sigma
    a, b = (0.0 - mu) / sigma, np.inf
    return sp_truncnorm.ppf(u, a=a, b=b, loc=mu, scale=sigma)


def inv_cdf_aov_lognormal(u: np.ndarray, params: AOVLognormalParams) -> np.ndarray:
    u = np.clip(u, 1e-12, 1 - 1e-12)
    # SciPy lognorm: s=sigma, scale=exp(mu)
    return sp_lognorm.ppf(u, s=params.sigma_log, scale=math.exp(params.mu_log))


# -------------------------
# Copulas
# -------------------------
def _chol2x2(rho: float) -> np.ndarray:
    rho = float(np.clip(rho, -0.999, 0.999))
    return np.array([[1.0, 0.0], [rho, math.sqrt(1.0 - rho * rho)]], dtype=float)


def sample_gaussian_copula_u(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    L = _chol2x2(rho)
    z = rng.normal(size=(n, 2))
    y = z @ L.T
    u = sp_norm.cdf(y)
    return np.clip(u, 1e-12, 1 - 1e-12)


def sample_t_copula_u(n: int, rho: float, nu: float, rng: np.random.Generator) -> np.ndarray:
    L = _chol2x2(rho)
    z = rng.normal(size=(n, 2))
    y = z @ L.T  # correlated normals

    w = sp_chi2.rvs(df=nu, size=n, random_state=rng)
    scale = np.sqrt(nu / w).reshape(-1, 1)
    t_samples = y * scale

    u = sp_t.cdf(t_samples, df=nu)
    return np.clip(u, 1e-12, 1 - 1e-12)


# -------------------------
# Main figure
# -------------------------
def load_weekly_panel(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing weekly panel at: {path}")
    return pd.read_parquet(path)


def main() -> None:
    if not HAS_SCIPY:
        raise RuntimeError("SciPy is required for Fig17 (t-copula + CDF/PPF). Please install scipy.")

    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=str, default=str(IN_PANEL_PARQUET))
    ap.add_argument("--orders_col", type=str, default="")
    ap.add_argument("--aov_col", type=str, default="")
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--nu", type=float, default=4.0)
    ap.add_argument("--rho_min", type=float, default=-0.6)
    ap.add_argument("--rho_max", type=float, default=0.6)
    ap.add_argument("--rho_steps", type=int, default=7)
    args = ap.parse_args()

    df = load_weekly_panel(Path(args.panel))
    orders_col = args.orders_col.strip() or _infer_col(df, ("orders", "weekly_orders", "num_orders", "order_cnt"))
    aov_col = args.aov_col.strip() or _infer_col(df, ("aov", "avg_order_value", "weekly_aov"))

    sub = df[[orders_col, aov_col]].dropna()
    o = sub[orders_col].to_numpy(dtype=float)
    a = sub[aov_col].to_numpy(dtype=float)

    o = o[np.isfinite(o)]
    a = a[np.isfinite(a)]
    o = o[o >= 0]
    a = a[a > 0]

    if o.size < 20 or a.size < 20:
        raise RuntimeError(f"Too few samples: orders={o.size}, aov={a.size}")

    rng = np.random.default_rng(int(args.seed))

    # Fit baseline marginals (match your report baseline)
    ot_tr = fit_orders_truncnorm(o)
    at_ln = fit_aov_lognormal(a)

    rho_grid = np.linspace(args.rho_min, args.rho_max, int(args.rho_steps))

    results = []
    for rho in rho_grid:
        # Gaussian copula U -> inverse marginals
        u_g = sample_gaussian_copula_u(args.n, float(rho), rng)
        O_g = inv_cdf_orders_truncnorm(u_g[:, 0], ot_tr)
        A_g = inv_cdf_aov_lognormal(u_g[:, 1], at_ln)
        R_g = O_g * A_g
        var_g, cvar_g = compute_var_cvar(R_g, alpha=float(args.alpha))

        # t-copula U -> inverse marginals
        u_t = sample_t_copula_u(args.n, float(rho), nu=float(args.nu), rng=rng)
        O_t = inv_cdf_orders_truncnorm(u_t[:, 0], ot_tr)
        A_t = inv_cdf_aov_lognormal(u_t[:, 1], at_ln)
        R_t = O_t * A_t
        var_t, cvar_t = compute_var_cvar(R_t, alpha=float(args.alpha))

        results.append(
            {
                "rho": float(rho),
                "VaR_gaussian": float(var_g),
                "CVaR_gaussian": float(cvar_g),
                "VaR_tcopula": float(var_t),
                "CVaR_tcopula": float(cvar_t),
                "nu": float(args.nu),
            }
        )

    res = pd.DataFrame(results)

    # Plot
    fig = plt.figure(figsize=(10.5, 5.8))
    ax = plt.gca()

    ax.plot(res["rho"], res["VaR_gaussian"], marker="o", linestyle="-", label=f"VaR Gaussian (α={args.alpha:.2f})")
    ax.plot(res["rho"], res["CVaR_gaussian"], marker="o", linestyle="--", label=f"CVaR Gaussian (α={args.alpha:.2f})")
    ax.plot(res["rho"], res["VaR_tcopula"], marker="s", linestyle="-", label=f"VaR t-copula (ν={args.nu:g})")
    ax.plot(res["rho"], res["CVaR_tcopula"], marker="s", linestyle="--", label=f"CVaR t-copula (ν={args.nu:g})")

    ax.set_xlabel("Copula dependence parameter (rho)")
    ax.set_ylabel("Revenue tail metric")
    ax.set_title("Fig.17 — Tail-risk sensitivity to copula family (Gaussian vs t-copula) under rho-sweep")
    ax.axvline(0.0, linewidth=0.8)
    ax.grid(True, alpha=0.25)
    ax.legend()

    note = (
        "Same marginals fixed (Orders: TruncNorm@0, AOV: Lognormal). Only dependence family changes.\n"
        "Gaussian: no tail dependence. t-copula: tail dependence (ν controls strength)."
    )
    fig.text(0.01, 0.01, note, fontsize=8, va="bottom")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(OUT_FIG17, dpi=200)
    plt.close(fig)

    audit: Dict[str, Any] = {
        "fig": "fig17",
        "panel_path": str(Path(args.panel).resolve()),
        "columns": {"orders": orders_col, "aov": aov_col},
        "n_rows_used": int(sub.shape[0]),
        "n_mc": int(args.n),
        "alpha": float(args.alpha),
        "seed": int(args.seed),
        "nu": float(args.nu),
        "rho_grid": [float(x) for x in rho_grid],
        "orders_truncnorm_params": asdict(ot_tr),
        "aov_lognormal_params": asdict(at_ln),
        "results_table": res.to_dict(orient="records"),
    }
    OUT_AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] Wrote: {OUT_FIG17}")
    print(f"[OK] Audit: {OUT_AUDIT}")


if __name__ == "__main__":
    main()
