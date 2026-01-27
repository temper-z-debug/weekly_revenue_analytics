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


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = find_project_root(THIS_FILE)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASETS_DIR = PROCESSED_DIR / "datasets"
AUDITS_DIR = PROCESSED_DIR / "audits"
FIG_DIR = PROJECT_ROOT / "figures"
AUDITS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

IN_PANEL_PARQUET = DATASETS_DIR / "weekly_panel.parquet"
IN_PANEL_CSV = DATASETS_DIR / "weekly_panel.csv"


def load_weekly_panel() -> pd.DataFrame:
    if IN_PANEL_PARQUET.exists():
        try:
            return pd.read_parquet(IN_PANEL_PARQUET)
        except Exception:
            pass
    if IN_PANEL_CSV.exists():
        df = pd.read_csv(IN_PANEL_CSV, encoding="utf-8-sig")
        df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
        return df
    raise FileNotFoundError("weekly_panel not found.")


def moving_block_bootstrap(x: np.ndarray, block_len: int, n_boot: int, seed: int = 42) -> np.ndarray:
    """
    Moving Block Bootstrap (MBB) for a 1D time series.
    Returns bootstrap samples with same length as x: shape (n_boot, n).
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    n = len(x)
    if block_len <= 1:
        raise ValueError("block_len must be >=2")
    if block_len > n:
        raise ValueError("block_len must be <= n")

    # all possible blocks
    n_blocks = n - block_len + 1
    blocks = np.stack([x[i : i + block_len] for i in range(n_blocks)], axis=0)  # (n_blocks, block_len)

    # how many blocks to stitch
    k = int(np.ceil(n / block_len))

    out = np.empty((n_boot, n), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_blocks, size=k)
        sample = blocks[idx].reshape(-1)[:n]
        out[b, :] = sample
    return out


def var_cvar(sample: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    q = float(np.quantile(sample, alpha))
    tail = sample[sample <= q]
    cvar = float(np.mean(tail)) if len(tail) > 0 else q
    return q, cvar


def main():
    df = load_weekly_panel()
    if "revenue" not in df.columns or "week_start" not in df.columns:
        raise ValueError("Need columns: week_start, revenue")

    d = df.copy()
    d["week_start"] = pd.to_datetime(d["week_start"], errors="coerce")
    d["revenue"] = pd.to_numeric(d["revenue"], errors="coerce")
    d = d.dropna(subset=["week_start", "revenue"]).sort_values("week_start").reset_index(drop=True)

    x = d["revenue"].values.astype(float)
    n = len(x)
    if n < 80:
        raise ValueError(f"Need longer weekly series for bootstrap UQ. n={n} (recommend 80+)")

    # hyperparams (can tune)
    block_len = 8          # 8-week blocks (captures short-term dependence)
    n_boot = 2000
    alpha = 0.05

    boot = moving_block_bootstrap(x, block_len=block_len, n_boot=n_boot, seed=42)

    # For each bootstrap sample, compute VaR/CVaR on the bootstrapped distribution
    vars_ = []
    cvars_ = []
    for b in range(n_boot):
        v, c = var_cvar(boot[b], alpha=alpha)
        vars_.append(v)
        cvars_.append(c)

    vars_ = np.array(vars_, dtype=float)
    cvars_ = np.array(cvars_, dtype=float)

    # point estimate from original series (empirical)
    var0, cvar0 = var_cvar(x, alpha=alpha)

    summary = {
        "n_weeks": int(n),
        "block_len": int(block_len),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "VaR_point": float(var0),
        "CVaR_point": float(cvar0),
        "VaR_boot_mean": float(vars_.mean()),
        "VaR_boot_ci95": [float(np.quantile(vars_, 0.025)), float(np.quantile(vars_, 0.975))],
        "CVaR_boot_mean": float(cvars_.mean()),
        "CVaR_boot_ci95": [float(np.quantile(cvars_, 0.025)), float(np.quantile(cvars_, 0.975))],
        "note": "Moving Block Bootstrap preserves short-range dependence; CI reflects sampling uncertainty under this resampling scheme.",
    }

    out_json = AUDITS_DIR / "uq_block_bootstrap_var_cvar.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {out_json}")

    # plot bootstrap distributions
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.hist(vars_, bins=40, alpha=0.65, label="VaR boot")
    ax.axvline(var0, linestyle="--", linewidth=2, label=f"VaR point={var0:,.0f}")
    ax.set_title("Block Bootstrap UQ: VaR distribution")
    ax.set_xlabel("VaR")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    out_fig1 = FIG_DIR / "fig_uq_var_bootstrap.png"
    fig.savefig(out_fig1, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_fig1}")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.hist(cvars_, bins=40, alpha=0.65, label="CVaR boot")
    ax.axvline(cvar0, linestyle="--", linewidth=2, label=f"CVaR point={cvar0:,.0f}")
    ax.set_title("Block Bootstrap UQ: CVaR distribution")
    ax.set_xlabel("CVaR")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    out_fig2 = FIG_DIR / "fig_uq_cvar_bootstrap.png"
    fig.savefig(out_fig2, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_fig2}")

    print("\n[OK] Block bootstrap UQ completed.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
