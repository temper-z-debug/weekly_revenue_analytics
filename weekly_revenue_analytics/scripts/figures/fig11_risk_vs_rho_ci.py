from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm as sp_norm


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
OUTPUTS_DIR = PROCESSED_DIR / "outputs"
PARAMS_DIR = PROCESSED_DIR / "params"
SIM_DIR = PROCESSED_DIR / "sim"
LEGACY_DIR = PROCESSED_DIR / "legacy"

for d in [DATASETS_DIR, AUDITS_DIR, OUTPUTS_DIR, PARAMS_DIR, SIM_DIR, LEGACY_DIR]:
    d.mkdir(parents=True, exist_ok=True)

FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---- Inputs/Outputs (new layout) ----
IN_PARAMS = PARAMS_DIR / "fig09_uq_params.json"  # produced by Fig09

OUT_FIG = FIG_DIR / "fig11.png"
OUT_CSV = OUTPUTS_DIR / "fig11_risk_vs_rho_ci.csv"
OUT_META = OUTPUTS_DIR / "fig11_risk_vs_rho_ci.json"

# cache heavy reference sample for gamma PPF approximation (now parameter-aware)
GAMMA_REF_CACHE = SIM_DIR / "fig11_gamma_ref.npz"

# ---- Config (report aligned) ----
ALPHA = 0.05
N_SIM = 50_000
RHO_GRID = [-0.6, -0.3, 0.0, 0.3, 0.6]

N_REP = 30
BASE_SEED = 202

GAMMA_PPF_REF_N = 250_000
GAMMA_PPF_REF_SEED = 7


def _validate_config(alpha: float, rho_grid: list[float]) -> None:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0,1). Got {alpha}.")
    for r in rho_grid:
        if not (-1.0 <= r <= 1.0):
            raise ValueError(f"rho must be in [-1,1]. Got {r} in rho_grid.")


def gaussian_copula_normals(n: int, rho: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Draw (Z1, Z2) ~ N(0, Σ) with corr(Z1,Z2)=rho.
    This is the latent Gaussian used by the Gaussian copula.
    """
    rho = float(np.clip(rho, -1.0, 1.0))
    z1 = rng.normal(size=n)
    eps = rng.normal(size=n)
    z2 = rho * z1 + np.sqrt(max(1.0 - rho * rho, 0.0)) * eps
    return z1, z2


def build_or_load_gamma_ref(k: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      ref_sorted: sorted samples from Gamma(k, theta)
      qs:         uniform grid in [0,1] with same length as ref_sorted
    Cache is parameter-aware to avoid silent reuse across different k/theta.
    """
    if GAMMA_REF_CACHE.exists():
        data = np.load(GAMMA_REF_CACHE)
        ref = data["ref"]
        qs = data["qs"]
        meta = json.loads(str(data["meta"].item()))
        ok = (
            ref.ndim == 1
            and qs.ndim == 1
            and ref.size == qs.size
            and meta.get("k") == float(k)
            and meta.get("theta") == float(theta)
            and meta.get("n") == int(GAMMA_PPF_REF_N)
            and meta.get("seed") == int(GAMMA_PPF_REF_SEED)
        )
        if ok and ref.size >= 10_000:
            return ref, qs

    rng = np.random.default_rng(GAMMA_PPF_REF_SEED)
    ref = rng.gamma(shape=k, scale=theta, size=GAMMA_PPF_REF_N)
    ref.sort()
    qs = np.linspace(0.0, 1.0, ref.size, endpoint=True)

    meta = {"k": float(k), "theta": float(theta), "n": int(GAMMA_PPF_REF_N), "seed": int(GAMMA_PPF_REF_SEED)}
    np.savez_compressed(GAMMA_REF_CACHE, ref=ref, qs=qs, meta=json.dumps(meta))
    return ref, qs


def gamma_ppf_from_ref(u: np.ndarray, ref_sorted: np.ndarray, qs: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    u = np.clip(u, 0.0, 1.0)
    return np.interp(u, qs, ref_sorted)


def var_cvar_from_samples(x: np.ndarray, alpha: float) -> tuple[float, float]:
    q = float(np.quantile(x, alpha))
    tail = x[x <= q]
    cvar = float(tail.mean()) if tail.size else q
    return q, cvar


def main() -> None:
    _validate_config(ALPHA, RHO_GRID)

    print("=" * 80)
    print("Figure: Fig11 (VaR/CVaR vs rho with 95% CI)")
    print(f"Input params: {IN_PARAMS}")
    print(f"Outputs: {OUT_FIG}")
    print(f"         {OUT_CSV}")
    print(f"         {OUT_META}")
    print("=" * 80)

    if not IN_PARAMS.exists():
        raise FileNotFoundError(
            f"Missing {IN_PARAMS}. Please run Fig09 first to generate fig09_uq_params.json."
        )

    params = json.loads(IN_PARAMS.read_text(encoding="utf-8"))
    mu_O = float(params["orders_fit"]["mu"])
    sd_O = float(params["orders_fit"]["sd"])
    k_A = float(params["aov_fit"]["k"])
    theta_A = float(params["aov_fit"]["theta"])

    print("[Info] Loading/building Gamma reference sample for inverse-CDF approximation...")
    gamma_ref, gamma_qs = build_or_load_gamma_ref(k=k_A, theta=theta_A)

    rows: list[dict[str, float | int]] = []
    for rho in RHO_GRID:
        var_list: list[float] = []
        cvar_list: list[float] = []

        rho_key = int(round((float(rho) + 1.0) * 1000.0))
        for rep in range(N_REP):
            rng = np.random.default_rng(BASE_SEED + rho_key + rep)

            # Key optimization: avoid U=cdf(z1) then Z=ppf(U); z1 is already N(0,1).
            z1, z2 = gaussian_copula_normals(N_SIM, rho=rho, rng=rng)

            O = mu_O + sd_O * z1
            O = np.clip(O, 0.0, None)

            V = sp_norm.cdf(z2)
            A = gamma_ppf_from_ref(V, gamma_ref, gamma_qs)

            R = O * A
            v, cv = var_cvar_from_samples(R, ALPHA)

            var_list.append(v)
            cvar_list.append(cv)

        var_arr = np.asarray(var_list, dtype=float)
        cvar_arr = np.asarray(cvar_list, dtype=float)

        rows.append(
            {
                "rho": float(rho),
                "VaR_mean": float(var_arr.mean()),
                "VaR_se": float(var_arr.std(ddof=1) / np.sqrt(var_arr.size)),
                "CVaR_mean": float(cvar_arr.mean()),
                "CVaR_se": float(cvar_arr.std(ddof=1) / np.sqrt(cvar_arr.size)),
                "n_rep": int(N_REP),
                "n_sim": int(N_SIM),
                "alpha": float(ALPHA),
            }
        )

    out = pd.DataFrame(rows).sort_values("rho").reset_index(drop=True)

    z_crit = 1.96  # report-aligned
    out["VaR_ci_low"] = out["VaR_mean"] - z_crit * out["VaR_se"]
    out["VaR_ci_high"] = out["VaR_mean"] + z_crit * out["VaR_se"]
    out["CVaR_ci_low"] = out["CVaR_mean"] - z_crit * out["CVaR_se"]
    out["CVaR_ci_high"] = out["CVaR_mean"] + z_crit * out["CVaR_se"]

    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"[Write] {OUT_CSV}")

    meta = {
        "alpha": ALPHA,
        "n_sim": N_SIM,
        "n_rep": N_REP,
        "rho_grid": RHO_GRID,
        "base_seed": BASE_SEED,
        "gamma_ppf_ref_n": GAMMA_PPF_REF_N,
        "gamma_ppf_ref_seed": GAMMA_PPF_REF_SEED,
        "gamma_ref_cache": str(GAMMA_REF_CACHE),
        "marginals_source": str(IN_PARAMS),
        "notes": [
            "Fixed marginals read from fig09_uq_params.json.",
            "Dependence varies via Gaussian copula correlation rho.",
            "Orders: Normal(mu, sd) using latent z1, clipped at 0 (avoids redundant cdf/ppf round-trip).",
            "AOV: Gamma inverse-CDF approximated by parameter-aware reference-sample interpolation (cached).",
            "95% CI computed as mean ± 1.96*SE across replications.",
        ],
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {OUT_META}")

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.errorbar(
        out["rho"].values,
        out["VaR_mean"].values,
        yerr=z_crit * out["VaR_se"].values,
        fmt="o-",
        capsize=4,
        label=f"VaR@{ALPHA:.2f} (95% CI)",
    )

    ax.errorbar(
        out["rho"].values,
        out["CVaR_mean"].values,
        yerr=z_crit * out["CVaR_se"].values,
        fmt="o-",
        capsize=4,
        label=f"CVaR@{ALPHA:.2f} (95% CI)",
    )

    ax.set_title("Fig11 - VaR/CVaR vs Copula Correlation (rho) with 95% CI")
    ax.set_xlabel("Copula correlation (rho)")
    ax.set_ylabel("Risk metric (simulated revenue)")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="best")

    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.12)
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Write] {OUT_FIG}")

    print("[OK] Fig11 completed.")


if __name__ == "__main__":
    main()
