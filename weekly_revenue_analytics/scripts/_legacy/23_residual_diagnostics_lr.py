from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression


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


def acf_np(x: np.ndarray, nlags: int = 30) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x = x - x.mean()
    denom = np.sum(x * x)
    out = [1.0]
    for k in range(1, nlags + 1):
        num = np.sum(x[:-k] * x[k:])
        out.append(float(num / denom) if denom > 0 else 0.0)
    return np.array(out, dtype=float)


def main():
    df = load_weekly_panel()
    required = ["week_start", "revenue"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns: {miss}")

    d = df.copy()
    d["week_start"] = pd.to_datetime(d["week_start"], errors="coerce")
    d["revenue"] = pd.to_numeric(d["revenue"], errors="coerce")
    d = d.dropna(subset=["week_start", "revenue"]).sort_values("week_start").reset_index(drop=True)

    # simple baseline: lag1 + seasonal proxy
    d["revenue_lag1"] = d["revenue"].shift(1)
    woy = d["week_start"].dt.isocalendar().week.astype(int)
    d["woy_sin"] = np.sin(2 * np.pi * woy / 52.0)
    d["woy_cos"] = np.cos(2 * np.pi * woy / 52.0)
    d = d.dropna(subset=["revenue_lag1"]).copy()

    X = d[["revenue_lag1", "woy_sin", "woy_cos"]].values
    y = d["revenue"].values.astype(float)

    lr = LinearRegression()
    lr.fit(X, y)
    yhat = lr.predict(X)
    resid = y - yhat

    # save residuals
    out_csv = AUDITS_DIR / "lr_residuals_in_sample.csv"
    out_df = d[["week_start", "revenue"]].copy()
    out_df["lr_pred"] = yhat
    out_df["residual"] = resid
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[Write] {out_csv}")

    # residual stats
    nlags = 30
    acf_vals = acf_np(resid, nlags=nlags)
    summary = {
        "n": int(len(d)),
        "coef": {
            "intercept": float(lr.intercept_),
            "revenue_lag1": float(lr.coef_[0]),
            "woy_sin": float(lr.coef_[1]),
            "woy_cos": float(lr.coef_[2]),
        },
        "resid_mean": float(np.mean(resid)),
        "resid_std": float(np.std(resid, ddof=1)),
        "acf_lags": int(nlags),
        "acf": [float(x) for x in acf_vals.tolist()],
        "note": "If ACF shows significant structure, consider ARIMA/state-space or block bootstrap UQ (already provided).",
    }
    out_json = AUDITS_DIR / "lr_residual_diagnostics.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {out_json}")

    # plot 1: residual vs time
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(d["week_start"], resid, label="Residual (y - yhat)")
    ax.axhline(0.0, linestyle="--", linewidth=1.0, label="0")
    ax.set_title("Residual diagnostics: residual vs time")
    ax.set_xlabel("Week start")
    ax.set_ylabel("Residual")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    out_fig1 = FIG_DIR / "fig_resid_time.png"
    fig.savefig(out_fig1, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_fig1}")

    # plot 2: residual vs fitted
    fig, ax = plt.subplots(figsize=(7.8, 6.0))
    ax.scatter(yhat, resid, s=16, alpha=0.8)
    ax.axhline(0.0, linestyle="--", linewidth=1.0)
    ax.set_title("Residual diagnostics: residual vs fitted")
    ax.set_xlabel("Fitted value")
    ax.set_ylabel("Residual")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    fig.tight_layout()
    out_fig2 = FIG_DIR / "fig_resid_fitted.png"
    fig.savefig(out_fig2, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_fig2}")

    # plot 3: ACF bar plot
    fig, ax = plt.subplots(figsize=(11, 4.8))
    lags = np.arange(0, nlags + 1)
    ax.bar(lags, acf_vals)
    ax.set_title("Residual ACF (manual)")
    ax.set_xlabel("Lag")
    ax.set_ylabel("ACF")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    fig.tight_layout()
    out_fig3 = FIG_DIR / "fig_resid_acf.png"
    fig.savefig(out_fig3, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_fig3}")

    print("\n[OK] Residual diagnostics completed.")


if __name__ == "__main__":
    main()
