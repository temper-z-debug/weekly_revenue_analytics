from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error


# =========================
# Root resolver
# =========================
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
    """
    Load weekly_panel from parquet first, fallback to CSV.
    Expect: week_start (datetime-like), revenue (numeric).
    """
    if IN_PANEL_PARQUET.exists():
        try:
            return pd.read_parquet(IN_PANEL_PARQUET)
        except Exception as e:
            print(f"[WARN] Failed to read parquet ({type(e).__name__}: {e}). Falling back to CSV.")
    if IN_PANEL_CSV.exists():
        df = pd.read_csv(IN_PANEL_CSV, encoding="utf-8-sig")
        df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
        return df
    raise FileNotFoundError("weekly_panel not found. Run ETL first to generate data/processed/datasets/weekly_panel.*")


def make_features(df: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """
    Minimal feature set for rolling-origin evaluation:
      - revenue_lag1
      - week-of-year cyclical season proxy: sin/cos
    """
    d = df.sort_values("week_start").copy()
    d["revenue"] = pd.to_numeric(d["revenue"], errors="coerce")
    d = d.dropna(subset=["week_start", "revenue"]).copy()

    d["revenue_lag1"] = d["revenue"].shift(lag)

    woy = pd.to_datetime(d["week_start"]).dt.isocalendar().week.astype(int)
    d["woy_sin"] = np.sin(2 * np.pi * woy / 52.0)
    d["woy_cos"] = np.cos(2 * np.pi * woy / 52.0)

    d = d.dropna(subset=["revenue_lag1"]).copy()
    return d


def rolling_origin_eval(
    d: pd.DataFrame,
    train_min: int = 60,
    horizon: int = 1,
    step: int = 1,
    use_rf: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Expanding-window rolling origin evaluation (H=1 by default).
    Each fold:
      train = [0:t)
      test  = [t : t+horizon)

    Models:
      - LR baseline on X
      - RF residual corrector: fit RF on (y - LR_pred) using same X
    """
    cols = ["revenue_lag1", "woy_sin", "woy_cos"]
    ycol = "revenue"

    rows = []
    n = len(d)

    for t in range(train_min, n - horizon + 1, step):
        train = d.iloc[:t].copy()
        test = d.iloc[t : t + horizon].copy()

        Xtr = train[cols].values
        ytr = train[ycol].values
        Xte = test[cols].values
        yte = test[ycol].values

        lr = LinearRegression()
        lr.fit(Xtr, ytr)
        lr_hat = lr.predict(Xte)

        out = {
            "fold_end_train_week": str(pd.to_datetime(train["week_start"].iloc[-1]).date()),
            "test_week": str(pd.to_datetime(test["week_start"].iloc[0]).date()),
            "y_true": float(yte[0]),
            "lr_pred": float(lr_hat[0]),
            "lr_rmse": float(np.sqrt(mean_squared_error(yte, lr_hat))),
        }

        if use_rf:
            # residual corrector
            lr_tr_hat = lr.predict(Xtr)
            res_tr = ytr - lr_tr_hat

            rf = RandomForestRegressor(
                n_estimators=400,
                random_state=seed,
                min_samples_leaf=3,
            )
            rf.fit(Xtr, res_tr)

            rf_hat = lr_hat + rf.predict(Xte)
            out["rf_pred"] = float(rf_hat[0])
            out["rf_rmse"] = float(np.sqrt(mean_squared_error(yte, rf_hat)))

        rows.append(out)

    return pd.DataFrame(rows)


def main():
    # -------------------------
    # Load + basic checks
    # -------------------------
    df = load_weekly_panel()
    required = ["week_start", "revenue"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns: {miss}")

    d = df.copy()
    d["week_start"] = pd.to_datetime(d["week_start"], errors="coerce")
    d["revenue"] = pd.to_numeric(d["revenue"], errors="coerce")
    d = d.dropna(subset=["week_start", "revenue"]).sort_values("week_start").reset_index(drop=True)

    d = make_features(d, lag=1)
    if len(d) < 80:
        raise ValueError(f"Not enough data for rolling CV. n={len(d)} (recommend 80+)")

    # -------------------------
    # Rolling-origin CV
    # -------------------------
    res = rolling_origin_eval(d, train_min=60, horizon=1, step=1, use_rf=True, seed=42)

    out_csv = AUDITS_DIR / "rolling_origin_cv_results.csv"
    res.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[Write] {out_csv}")

    summary = {
        "n_folds": int(len(res)),
        "train_min": 60,
        "horizon": 1,
        "step": 1,
        "lr_rmse_mean": float(res["lr_rmse"].mean()),
        "lr_rmse_std": float(res["lr_rmse"].std(ddof=1)),
    }
    if "rf_rmse" in res.columns:
        summary["rf_rmse_mean"] = float(res["rf_rmse"].mean())
        summary["rf_rmse_std"] = float(res["rf_rmse"].std(ddof=1))

    out_json = AUDITS_DIR / "rolling_origin_cv_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {out_json}")

    # -------------------------
    # Fig.14 (single figure)
    # -------------------------
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(pd.to_datetime(res["test_week"]), res["lr_rmse"], label="LR RMSE (per fold)")
    if "rf_rmse" in res.columns:
        ax.plot(pd.to_datetime(res["test_week"]), res["rf_rmse"], label="RF RMSE (per fold)")

    ax.set_title("Rolling-Origin CV: RMSE per fold (H=1)")
    ax.set_xlabel("Test week")
    ax.set_ylabel("RMSE")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()

    out_fig = FIG_DIR / "fig14_rolling_origin_cv_rmse.png"
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_fig}")

    print("\n[OK] Rolling-origin CV (Fig.14) completed.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
