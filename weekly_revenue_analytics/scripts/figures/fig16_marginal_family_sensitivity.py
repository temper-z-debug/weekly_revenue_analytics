# -*- coding: utf-8 -*-
"""
Fig16: Tail-risk sensitivity to marginal family choices (Orders & AOV)

Output:
  figures/fig16.png
  data/processed/audits/audit_fig16_marginal_family_sensitivity.json

Run:
  python scripts/16_marginal_family_sensitivity.py
  python scripts/16_marginal_family_sensitivity.py --n 80000 --seed 7 --alpha 0.05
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

# Optional SciPy
try:
    from scipy.stats import truncnorm as sp_truncnorm, gamma as sp_gamma, nbinom as sp_nbinom
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False
    sp_truncnorm = None
    sp_gamma = None
    sp_nbinom = None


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

OUT_FIG16 = FIG_DIR / "fig16.png"
OUT_AUDIT = AUDITS_DIR / "audit_fig16_marginal_family_sensitivity.json"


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
    if x.size == 0:
        return (float("nan"), float("nan"))
    var = float(np.quantile(x, alpha))
    tail = x[x <= var]
    cvar = float(np.mean(tail)) if tail.size > 0 else var
    return var, cvar


def _safe_positive(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.where(x > eps, x, eps)


# -------------------------
# Marginal fitting
# -------------------------
@dataclass
class OrdersTruncNormParams:
    mu: float
    sigma: float


@dataclass
class OrdersNegBinParams:
    r: float
    p: float


@dataclass
class AOVLognormalParams:
    mu_log: float
    sigma_log: float


@dataclass
class AOVGammaParams:
    k: float
    theta: float


def fit_orders_truncnorm(o: np.ndarray) -> OrdersTruncNormParams:
    o = o[np.isfinite(o)]
    o = o[o >= 0]
    mu = float(np.mean(o))
    sigma = float(np.std(o, ddof=1)) if o.size >= 2 else 1.0
    sigma = max(sigma, 1e-9)
    return OrdersTruncNormParams(mu=mu, sigma=sigma)


def fit_orders_negbin_mom(o: np.ndarray) -> OrdersNegBinParams:
    o = o[np.isfinite(o)]
    o = o[o >= 0]
    mu = float(np.mean(o))
    var = float(np.var(o, ddof=1)) if o.size >= 2 else mu
    mu = max(mu, 1e-9)

    if var <= mu * (1.0 + 1e-6):
        r = 1e6  # approx Poisson
    else:
        r = (mu * mu) / (var - mu)
        r = max(r, 1e-6)

    p = r / (r + mu)
    p = float(min(max(p, 1e-9), 1 - 1e-9))
    return OrdersNegBinParams(r=float(r), p=p)


def fit_aov_lognormal(a: np.ndarray) -> AOVLognormalParams:
    a = a[np.isfinite(a)]
    a = a[a > 0]
    loga = np.log(_safe_positive(a))
    mu_log = float(np.mean(loga))
    sigma_log = float(np.std(loga, ddof=1)) if loga.size >= 2 else 1.0
    sigma_log = max(sigma_log, 1e-9)
    return AOVLognormalParams(mu_log=mu_log, sigma_log=sigma_log)


def fit_aov_gamma_mom(a: np.ndarray) -> AOVGammaParams:
    a = a[np.isfinite(a)]
    a = a[a > 0]
    mu = float(np.mean(a))
    var = float(np.var(a, ddof=1)) if a.size >= 2 else mu * mu
    mu = max(mu, 1e-9)
    var = max(var, 1e-9)
    k = (mu * mu) / var
    theta = var / mu
    return AOVGammaParams(k=float(k), theta=float(theta))


# -------------------------
# Sampling from marginals
# -------------------------
def sample_orders_truncnorm(params: OrdersTruncNormParams, n: int, rng: np.random.Generator) -> np.ndarray:
    mu, sigma = params.mu, params.sigma
    if HAS_SCIPY and sp_truncnorm is not None:
        a, b = (0.0 - mu) / sigma, np.inf
        return sp_truncnorm.rvs(a=a, b=b, loc=mu, scale=sigma, size=n, random_state=rng)
    # rejection fallback
    out = np.empty(n, dtype=float)
    filled = 0
    while filled < n:
        batch = int((n - filled) * 1.3) + 256
        draw = rng.normal(loc=mu, scale=sigma, size=batch)
        draw = draw[draw >= 0.0]
        take = min(draw.size, n - filled)
        if take > 0:
            out[filled:filled + take] = draw[:take]
            filled += take
    return out


def sample_orders_negbin(params: OrdersNegBinParams, n: int, rng: np.random.Generator) -> np.ndarray:
    r, p = params.r, params.p
    if HAS_SCIPY and sp_nbinom is not None:
        return sp_nbinom.rvs(n=r, p=p, size=n, random_state=rng).astype(float)
    # fallback: Poisson approx (mean of NB)
    mu = r * (1.0 - p) / p
    return rng.poisson(lam=max(mu, 1e-9), size=n).astype(float)


def sample_aov_lognormal(params: AOVLognormalParams, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.lognormal(mean=params.mu_log, sigma=params.sigma_log, size=n).astype(float)


def sample_aov_gamma(params: AOVGammaParams, n: int, rng: np.random.Generator) -> np.ndarray:
    if HAS_SCIPY and sp_gamma is not None:
        return sp_gamma.rvs(a=params.k, scale=params.theta, size=n, random_state=rng).astype(float)
    return rng.gamma(shape=max(params.k, 1e-9), scale=max(params.theta, 1e-9), size=n).astype(float)


# -------------------------
# Main figure
# -------------------------
def load_weekly_panel(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing weekly panel at: {path}")
    return pd.read_parquet(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=str, default=str(IN_PANEL_PARQUET))
    ap.add_argument("--orders_col", type=str, default="")
    ap.add_argument("--aov_col", type=str, default="")
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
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

    # Fit marginals
    ot_tr = fit_orders_truncnorm(o)
    ot_nb = fit_orders_negbin_mom(o)
    at_ln = fit_aov_lognormal(a)
    at_ga = fit_aov_gamma_mom(a)

    scenarios = [
        ("truncnorm", "lognormal"),
        ("truncnorm", "gamma"),
        ("negbin", "lognormal"),
        ("negbin", "gamma"),
    ]

    rows = []
    for o_kind, a_kind in scenarios:
        O = sample_orders_truncnorm(ot_tr, args.n, rng) if o_kind == "truncnorm" else sample_orders_negbin(ot_nb, args.n, rng)
        A = sample_aov_lognormal(at_ln, args.n, rng) if a_kind == "lognormal" else sample_aov_gamma(at_ga, args.n, rng)
        R = O * A
        var, cvar = compute_var_cvar(R, alpha=float(args.alpha))
        rows.append({"o_kind": o_kind, "a_kind": a_kind, "VaR": var, "CVaR": cvar})

    res = pd.DataFrame(rows)

    # Plot
    fig = plt.figure(figsize=(10.5, 5.8))
    ax = plt.gca()

    x = np.arange(res.shape[0])
    width = 0.38
    ax.bar(x - width / 2, res["VaR"].values, width=width, label=f"VaR (alpha={args.alpha:.2f})")
    ax.bar(x + width / 2, res["CVaR"].values, width=width, label=f"CVaR (alpha={args.alpha:.2f})")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['o_kind']}\n{r['a_kind']}" for _, r in res.iterrows()], fontsize=9)
    ax.set_ylabel("Revenue tail metric")
    ax.set_title("Fig.16 — Tail-risk sensitivity to marginal family choices (Orders & AOV)")
    ax.legend()

    note = (
        "Scenarios: (Orders, AOV) = (TruncNorm, Lognormal), (TruncNorm, Gamma), (NegBin, Lognormal), (NegBin, Gamma).\n"
        "NegBin via method-of-moments; TruncNorm via mean/std with truncation at 0.\n"
        "Goal: structural sensitivity (marginal families), not only parameter sensitivity."
    )
    fig.text(0.01, 0.01, note, fontsize=8, va="bottom")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(OUT_FIG16, dpi=200)
    plt.close(fig)

    audit: Dict[str, Any] = {
        "fig": "fig16",
        "panel_path": str(Path(args.panel).resolve()),
        "columns": {"orders": orders_col, "aov": aov_col},
        "n_rows_used": int(sub.shape[0]),
        "n_mc": int(args.n),
        "alpha": float(args.alpha),
        "seed": int(args.seed),
        "HAS_SCIPY": bool(HAS_SCIPY),
        "orders_truncnorm_params": asdict(ot_tr),
        "orders_negbin_params": asdict(ot_nb),
        "aov_lognormal_params": asdict(at_ln),
        "aov_gamma_params": asdict(at_ga),
        "results_table": res.to_dict(orient="records"),
    }
    OUT_AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] Wrote: {OUT_FIG16}")
    print(f"[OK] Audit: {OUT_AUDIT}")
    if not HAS_SCIPY:
        print("[WARN] SciPy not detected; NB/Gamma sampling uses fallbacks where needed.")


if __name__ == "__main__":
    main()
