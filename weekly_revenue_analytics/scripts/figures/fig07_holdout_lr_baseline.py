from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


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
OUTPUTS_DIR = PROCESSED_DIR / "outputs"
AUDITS_DIR = PROCESSED_DIR / "audits"

IN_PANEL_PARQUET = DATASETS_DIR / "weekly_panel.parquet"
IN_PANEL_CSV = DATASETS_DIR / "weekly_panel.csv"

FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
AUDITS_DIR.mkdir(parents=True, exist_ok=True)

OUT_FIG = FIG_DIR / "fig07.png"
OUT_PRED = OUTPUTS_DIR / "fig07_lr_baseline_predictions.csv"
OUT_METRICS = OUTPUTS_DIR / "fig07_lr_baseline_metrics.json"

OUT_PEAKS = AUDITS_DIR / "fig07_peak_weeks_test.csv"
OUT_THRESH = AUDITS_DIR / "fig07_thresholds.json"


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-9) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred) + eps) / 2.0
    return float(np.mean(np.abs(y_true - y_pred) / denom))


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
        "Please run ETL first (scripts/etl/02_build_weekly_panel.py)."
    )


def style_time_axis_dense(ax, x_minor_weeks: int = 2, y_major_step: int | None = None):
    # ---- X axis: major monthly, minor weekly/biweekly ----
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=x_minor_weeks))

    # ---- Y axis: major/minor locators ----
    if y_major_step is None:
        # 自动给一个“好看”的步长（大致 6~10 条主网格）
        y0, y1 = ax.get_ylim()
        span = max(1.0, float(y1 - y0))
        candidates = [10000, 20000, 25000, 50000, 100000]
        y_major_step = min(candidates, key=lambda s: abs(span / s - 8))

    ax.yaxis.set_major_locator(mticker.MultipleLocator(y_major_step))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(y_major_step / 2))

    # ---- Grid: major + minor ----
    ax.grid(True, which="major", linestyle="--", linewidth=0.8, alpha=0.55)
    ax.grid(True, which="minor", linestyle="--", linewidth=0.5, alpha=0.30)

    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")



def annotate_top_k_text(
    ax,
    d: pd.DataFrame,
    x_col: str,
    y_col: str,
    k: int = 2,
    dy_frac: float = 0.03,
    text_fmt: str = "{date}\n{val:,.0f}",
    offsets: list[tuple[int, int]] | None = None,
):
    top = d.nlargest(k, y_col).copy().reset_index(drop=True)
    if top.empty:
        return

    # 默认偏移（points）
    if offsets is None or len(offsets) == 0:
        default_texty = int(max(8, min(30, round(400 * dy_frac))))  # dy_frac=0.03 -> ~12
        offsets = [(0, default_texty)] * len(top)

    for i, r in top.iterrows():
        x = pd.to_datetime(r[x_col])
        y = float(r[y_col])

        textx, texty = offsets[i] if i < len(offsets) else offsets[-1]

        ax.annotate(
            text_fmt.format(date=str(x.date()), val=y),
            xy=(x, y),
            xycoords="data",
            xytext=(textx, texty),
            textcoords="offset points",
            fontsize=9,
            ha="center",
            va="bottom",
        )


def make_baseline_dataset(df: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    d = df.sort_values("week_start").copy()
    d = d.dropna(subset=["week_start", "revenue"]).copy()
    d["revenue"] = pd.to_numeric(d["revenue"], errors="coerce")
    d = d.dropna(subset=["revenue"]).copy()

    d["revenue_lag1"] = d["revenue"].shift(lag)
    d = d.dropna(subset=["revenue_lag1"]).copy()
    return d


def time_holdout_split(d: pd.DataFrame, test_weeks: int = 20):
    if len(d) <= test_weeks + 5:
        raise ValueError(f"Not enough rows for holdout. n={len(d)}, test_weeks={test_weeks}")
    train = d.iloc[:-test_weeks].copy()
    test = d.iloc[-test_weeks:].copy()
    return train, test


def fit_predict_lr(train: pd.DataFrame, test: pd.DataFrame):
    Xtr = train[["revenue_lag1"]].values
    ytr = train["revenue"].values
    Xte = test[["revenue_lag1"]].values
    yte = test["revenue"].values

    lr = LinearRegression()
    lr.fit(Xtr, ytr)
    pred = lr.predict(Xte)
    return lr, yte, pred


def plot_fig07(test: pd.DataFrame, y_pred: np.ndarray, out_path: Path):
    pred_df = test[["week_start", "revenue"]].copy()
    pred_df["lr_pred"] = y_pred
    pred_df["residual"] = pred_df["revenue"] - pred_df["lr_pred"]

    peak_thr = float(pred_df["revenue"].quantile(0.90))
    pred_df["is_peak_test"] = pred_df["revenue"] >= peak_thr

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(pred_df["week_start"], pred_df["revenue"], label="Actual (test)")
    ax.plot(pred_df["week_start"], pred_df["lr_pred"], label="LR baseline (pred)")

    peaks = pred_df.loc[pred_df["is_peak_test"]].copy()
    ax.scatter(peaks["week_start"], peaks["revenue"], s=28, label="Peak weeks (test top decile)")

    ax.set_title("Fig07 - Chronological Holdout: Actual vs Linear Regression (Baseline)")
    ax.set_xlabel("Week start (test period)")
    ax.set_ylabel("Revenue")
    style_time_axis_dense(ax, x_minor_weeks=2, y_major_step=50000)
    ax.legend(loc="best")

    annotate_top_k_text(
        ax=ax,
        d=pred_df,
        x_col="week_start",
        y_col="revenue",
        k=2,
        dy_frac=0.03,
        text_fmt="{date}\n{val:,.0f}",
        offsets=[(-30, -8), (-20, 8)],
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_path}")

    return pred_df, peak_thr, int(pred_df["is_peak_test"].sum())


def write_audits(pred_df: pd.DataFrame, peak_thr: float, n_peak: int, test_weeks: int, lag: int, n_train: int, n_test: int):
    peaks = pred_df.loc[pred_df["is_peak_test"], ["week_start", "revenue", "lr_pred", "residual"]].copy()
    peaks["flag"] = "peak"
    peaks["week_start"] = pd.to_datetime(peaks["week_start"]).dt.strftime("%Y-%m-%d")
    peaks.to_csv(OUT_PEAKS, index=False, encoding="utf-8-sig")
    print(f"[Write] {OUT_PEAKS}")

    thresh = {
        "test_peak_threshold_p90": float(peak_thr),
        "n_peak": int(n_peak),
        "test_weeks": int(test_weeks),
        "lag_weeks": int(lag),
        "n_train": int(n_train),
        "n_test": int(n_test),
    }
    OUT_THRESH.write_text(json.dumps(thresh, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {OUT_THRESH}")


def main(test_weeks: int = 20, lag: int = 1) -> None:
    print("=" * 80)
    print("Figure: Fig07 (Holdout Actual vs LR baseline)")
    print(f"Input: {IN_PANEL_PARQUET} (fallback {IN_PANEL_CSV})")
    print(f"Output: {OUT_FIG}")
    print(f"Outputs: {OUTPUTS_DIR}")
    print(f"Audits: {AUDITS_DIR}")
    print("=" * 80)

    df = load_weekly_panel()
    required = ["week_start", "revenue"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"weekly_panel missing required columns: {missing}")

    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df = df.loc[df["week_start"].notna()].copy()

    d = make_baseline_dataset(df, lag=lag)
    train, test = time_holdout_split(d, test_weeks=test_weeks)

    lr, y_true, y_pred = fit_predict_lr(train, test)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    s_mape = smape(y_true, y_pred)

    print("[Metrics] (test)")
    print(f"  - MAE : {mae:,.3f}")
    print(f"  - RMSE: {rmse:,.3f}")
    print(f"  - sMAPE: {s_mape:.4f}")

    pred_df, peak_thr, n_peak = plot_fig07(test, y_pred, OUT_FIG)
    print(f"[Fig07] test peak threshold (p90) = {peak_thr:,.2f} (n_peak={n_peak})")

    pred_out = pred_df.copy()
    pred_out["week_start"] = pd.to_datetime(pred_out["week_start"]).dt.strftime("%Y-%m-%d")
    pred_out.to_csv(OUT_PRED, index=False, encoding="utf-8-sig")
    print(f"[Write] {OUT_PRED}")

    metrics = {
        "model": "LinearRegression baseline",
        "features": ["revenue_lag1"],
        "lag_weeks": int(lag),
        "test_weeks": int(test_weeks),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "test_peak_threshold_p90": float(peak_thr),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "sMAPE": float(s_mape),
        "intercept": float(lr.intercept_),
        "coef_revenue_lag1": float(lr.coef_[0]),
    }
    OUT_METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {OUT_METRICS}")

    write_audits(
        pred_df=pred_df,
        peak_thr=peak_thr,
        n_peak=n_peak,
        test_weeks=test_weeks,
        lag=lag,
        n_train=int(len(train)),
        n_test=int(len(test)),
    )

    print("\n[OK] Fig07 + baseline validation completed.")


if __name__ == "__main__":
    main(test_weeks=20, lag=1)
