from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "data").exists() and (p / "scripts").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root (expected data/ and scripts/ as siblings).")


try:
    from scipy.stats import norm as sp_norm  # type: ignore

    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False
    sp_norm = None


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = find_project_root(THIS_FILE)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PARAMS_DIR = PROCESSED_DIR / "params"
SIM_DIR = PROCESSED_DIR / "sim"
AUDITS_DIR = PROCESSED_DIR / "audits"

PARAMS_DIR.mkdir(parents=True, exist_ok=True)
SIM_DIR.mkdir(parents=True, exist_ok=True)
AUDITS_DIR.mkdir(parents=True, exist_ok=True)

FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

IN_PARAMS = PARAMS_DIR / "fig09_uq_params.json"
OUT_FIG = FIG_DIR / "fig10.png"
OUT_SIM_SUMMARY = SIM_DIR / "fig10_rho_sweep_summary.csv"
OUT_AUDIT = AUDITS_DIR / "fig10_rho_sweep_config.json"

N_SIM = 50_000
BASE_SEED = 123
RHO_GRID = [-0.6, -0.3, 0.0, 0.3, 0.6]
LEFT_TAIL_P_MAX = 0.10
ALPHA = 0.05  # for VaR/CVaR reporting per rho


def norm_cdf(z: np.ndarray) -> np.ndarray:
    if HAS_SCIPY:
        return sp_norm.cdf(z)  # type: ignore
    z = np.asarray(z, dtype=float)
    return np.vectorize(lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))))(z)


def norm_ppf(p: np.ndarray) -> np.ndarray:
    if HAS_SCIPY:
        return sp_norm.ppf(p)  # type: ignore

    p = np.asarray(p, dtype=float)
    eps = 1e-12
    p = np.clip(p, eps, 1.0 - eps)

    a = np.array(
        [
            -3.969683028665376e01,
            2.209460984245205e02,
            -2.759285104469687e02,
            1.383577518672690e02,
            -3.066479806614716e01,
            2.506628277459239e00,
        ]
    )
    b = np.array(
        [
            -5.447609879822406e01,
            1.615858368580409e02,
            -1.556989798598866e02,
            6.680131188771972e01,
            -1.328068155288572e01,
        ]
    )
    c = np.array(
        [
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e00,
            -2.549732539343734e00,
            4.374664141464968e00,
            2.938163982698783e00,
        ]
    )
    d = np.array(
        [
            7.784695709041462e-03,
            3.224671290700398e-01,
            2.445134137142996e00,
            3.754408661907416e00,
        ]
    )

    plow = 0.02425
    phigh = 1.0 - plow

    x = np.empty_like(p)

    mask_l = p < plow
    if np.any(mask_l):
        q = np.sqrt(-2.0 * np.log(p[mask_l]))
        x[mask_l] = (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
        x[mask_l] = -x[mask_l]

    mask_c = (p >= plow) & (p <= phigh)
    if np.any(mask_c):
        q = p[mask_c] - 0.5
        r = q * q
        x[mask_c] = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )

    mask_u = p > phigh
    if np.any(mask_u):
        q = np.sqrt(-2.0 * np.log(1.0 - p[mask_u]))
        x[mask_u] = (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )

    return x


def gaussian_copula_u(n: int, rho: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    z1 = rng.normal(size=n)
    z2 = rho * z1 + np.sqrt(max(1.0 - rho * rho, 0.0)) * rng.normal(size=n)
    u = norm_cdf(z1)
    v = norm_cdf(z2)
    return u, v


def gamma_ppf_approx(u: np.ndarray, k: float, theta: float, n_mc: int = 250_000, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ref = rng.gamma(shape=k, scale=theta, size=n_mc)
    ref.sort()
    qs = np.linspace(0, 1, len(ref), endpoint=True)
    u = np.asarray(u, dtype=float)
    u = np.clip(u, 0.0, 1.0)
    return np.interp(u, qs, ref)


def var_cvar_from_samples(x: np.ndarray, alpha: float) -> tuple[float, float]:
    q = float(np.quantile(x, alpha))
    tail = x[x <= q]
    cvar = float(np.mean(tail)) if len(tail) > 0 else q
    return q, cvar


def main() -> None:
    print("=" * 80)
    print("Figure: Fig10 (Copula dependence stress test: rho sweep CDF + left-tail inset)")
    print(f"Input params: {IN_PARAMS}")
    print(f"Output: {OUT_FIG}")
    print(f"Sim summary: {OUT_SIM_SUMMARY}")
    print(f"Audits: {OUT_AUDIT}")
    print("=" * 80)

    if not IN_PARAMS.exists():
        raise FileNotFoundError(f"Missing {IN_PARAMS}. Please run Fig09 first.")

    params = json.loads(IN_PARAMS.read_text(encoding="utf-8"))
    mu_O = float(params["orders_fit"]["mu"])
    sd_O = float(params["orders_fit"]["sd"])
    k_A = float(params["aov_fit"]["k"])
    theta_A = float(params["aov_fit"]["theta"])

    print("[Info] Building Gamma inverse-CDF approximation (empirical quantile interpolation)...")

    def gamma_ppf(u: np.ndarray) -> np.ndarray:
        return gamma_ppf_approx(u, k=k_A, theta=theta_A, n_mc=250_000, seed=7)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax_inset = inset_axes(ax, width="42%", height="45%", loc="lower right", borderpad=2)

    rows = []

    for rho in RHO_GRID:
        rng = np.random.default_rng(BASE_SEED + int((rho + 1.0) * 1000))

        U, V = gaussian_copula_u(N_SIM, rho=rho, rng=rng)

        Z = norm_ppf(U)
        O = mu_O + sd_O * Z
        O = np.clip(O, 0.0, None)

        A = gamma_ppf(V)

        R = O * A

        v, cv = var_cvar_from_samples(R, ALPHA)

        xs = np.sort(R)
        ps = np.linspace(0, 1, len(xs), endpoint=True)

        ax.plot(xs, ps, label=f"rho={rho:+.1f}")

        mask = ps <= LEFT_TAIL_P_MAX
        ax_inset.plot(xs[mask], ps[mask])

        rows.append(
            {
                "rho": float(rho),
                "seed": int(BASE_SEED + int((rho + 1.0) * 1000)),
                "n_sim": int(N_SIM),
                "alpha": float(ALPHA),
                "VaR_alpha": float(v),
                "CVaR_alpha": float(cv),
                "mean_R": float(np.mean(R)),
                "std_R": float(np.std(R, ddof=1)),
                "p01_R": float(np.quantile(R, 0.01)),
                "p05_R": float(np.quantile(R, 0.05)),
                "p50_R": float(np.quantile(R, 0.50)),
                "p95_R": float(np.quantile(R, 0.95)),
                "p99_R": float(np.quantile(R, 0.99)),
            }
        )

    ax.set_title("Fig10 - Copula Dependence Stress Test: Revenue CDF (rho sweep)")
    ax.set_xlabel("Simulated revenue")
    ax.set_ylabel("CDF")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="best")

    ax_inset.set_title("Left tail (p ≤ 0.10)", fontsize=9)
    ax_inset.set_xlabel("Revenue", fontsize=8)
    ax_inset.set_ylabel("CDF", fontsize=8)
    ax_inset.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    for t in ax_inset.get_xticklabels() + ax_inset.get_yticklabels():
        t.set_fontsize(8)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.12)
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight")
    plt.close(fig)

    sim_df = np.asarray(rows, dtype=object)
    # safer to write with pandas (available in your env); avoid importing earlier to keep script lean
    import pandas as pd  # local import

    pd.DataFrame(rows).to_csv(OUT_SIM_SUMMARY, index=False, encoding="utf-8-sig")
    print(f"[Write] {OUT_SIM_SUMMARY}")

    audit = {
        "n_sim": int(N_SIM),
        "base_seed": int(BASE_SEED),
        "rho_grid": [float(x) for x in RHO_GRID],
        "left_tail_p_max": float(LEFT_TAIL_P_MAX),
        "alpha": float(ALPHA),
        "scipy_available_for_norm": bool(HAS_SCIPY),
        "notes": [
            "Orders are generated via Z = Phi^{-1}(U), then O = mu + sd*Z clipped at 0.",
            "AOV generated via empirical Gamma PPF approximation using Monte Carlo quantile interpolation.",
            "Summary CSV includes VaR/CVaR and distribution moments per rho.",
        ],
    }
    OUT_AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {OUT_AUDIT}")

    print(f"[Write] {OUT_FIG}")
    if HAS_SCIPY:
        print("[Info] SciPy detected: used scipy.stats.norm for CDF/PPF.")
    else:
        print("[Info] SciPy not detected: used math.erf + Acklam PPF approximation.")
    print("[OK] Fig10 completed.")


if __name__ == "__main__":
    main()
