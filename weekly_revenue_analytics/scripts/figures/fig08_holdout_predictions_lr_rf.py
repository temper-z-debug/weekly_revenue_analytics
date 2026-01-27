from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker

from sklearn.metrics import mean_squared_error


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
OUTPUTS_DIR = PROCESSED_DIR / "outputs"
AUDITS_DIR = PROCESSED_DIR / "audits"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
AUDITS_DIR.mkdir(parents=True, exist_ok=True)

FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUT_FIG = FIG_DIR / "fig08.png"
OUT_AUDIT_PEAKS = AUDITS_DIR / "fig08_peak_weeks_test.csv"
OUT_AUDIT_THRESH = AUDITS_DIR / "fig08_thresholds.json"
OUT_METRICS = OUTPUTS_DIR / "fig08_metrics.json"


def pick_pred_file(outputs_dir: Path) -> Path:
    candidates = [
        outputs_dir / "fig08_season_predictions.csv",
        outputs_dir / "fig08_predictions.csv",
        outputs_dir / "weekly_predictions_with_drivers.csv",
        outputs_dir / "weekly_predictions.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "Prediction file not found. Expected one of:\n" + "\n".join([f"- {c}" for c in candidates])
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
    xcol: str,
    ycol: str,
    k: int = 2,
    offsets: list[tuple[int, int]] | None = None,
):
    """
    Annotate top-k points with independent (textx, texty) offsets.

    offsets: list of (textx, texty) in points.
             - index 0 applies to the largest point
             - index 1 applies to the 2nd largest point
             If shorter than k, the last offset is reused.
    """
    top = d.nlargest(k, ycol).copy().reset_index(drop=True)

    # default: same offset for all if not provided
    if offsets is None or len(offsets) == 0:
        offsets = [(0, 12)] * len(top)

    for i, r in top.iterrows():
        x = pd.to_datetime(r[xcol])
        y = float(r[ycol])

        textx, texty = offsets[i] if i < len(offsets) else offsets[-1]

        ax.annotate(
            f"{x.date()}\n{y:,.0f}",
            xy=(x, y),
            xycoords="data",
            xytext=(textx, texty),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def _first_present(df: pd.DataFrame, cols: list[str]) -> str | None:
    for c in cols:
        if c in df.columns:
            return c
    return None


def unify_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, str, list[tuple[str, str]]]:
    d = df.copy()

    if "week_start" not in d.columns:
        raise ValueError("Missing column: week_start")
    d["week_start"] = pd.to_datetime(d["week_start"], errors="coerce")
    d = d.dropna(subset=["week_start"]).sort_values("week_start").reset_index(drop=True)

    actual_col = _first_present(d, ["revenue", "actual", "y_true"])
    if not actual_col:
        raise ValueError("Missing actual revenue column (expected one of: revenue / actual / y_true).")
    d[actual_col] = pd.to_numeric(d[actual_col], errors="coerce")

    lr_src = _first_present(d, ["lr_season_pred", "lr_pred", "lr_drivers_pred", "lr_hat"])
    rf_src = _first_present(d, ["rf_season_pred", "rf_pred", "rf_drivers_pred", "rf_hat"])

    model_cols: list[tuple[str, str]] = []
    if lr_src:
        d["lr_pred"] = pd.to_numeric(d[lr_src], errors="coerce")
        model_cols.append(("LR", "lr_pred"))
    if rf_src:
        d["rf_pred"] = pd.to_numeric(d[rf_src], errors="coerce")
        model_cols.append(("RF", "rf_pred"))

    if not model_cols:
        raise ValueError("No prediction columns found (expected LR/RF prediction columns).")

    d = d.dropna(subset=[actual_col]).copy()
    for _, col in model_cols:
        d = d.dropna(subset=[col]).copy()

    return d, actual_col, model_cols


def compute_metrics(d: pd.DataFrame, actual_col: str, model_cols: list[tuple[str, str]]) -> dict:
    y = d[actual_col].values.astype(float)
    out: dict = {"n": int(len(d))}
    for name, col in model_cols:
        yhat = d[col].values.astype(float)
        rmse = float(np.sqrt(mean_squared_error(y, yhat)))
        smape = float(np.mean(np.abs(y - yhat) / ((np.abs(y) + np.abs(yhat) + 1e-9) / 2.0)))
        out[f"{name}_RMSE"] = rmse
        out[f"{name}_sMAPE"] = smape
    return out


def write_audits(d: pd.DataFrame, actual_col: str, p90: float, n_peak: int):
    peaks = d.loc[d[actual_col] >= p90, ["week_start", actual_col] + [c for c in ["lr_pred", "rf_pred"] if c in d.columns]].copy()
    peaks = peaks.rename(columns={actual_col: "actual"})
    peaks["week_start"] = peaks["week_start"].dt.strftime("%Y-%m-%d")
    peaks["flag"] = "peak"
    peaks.to_csv(OUT_AUDIT_PEAKS, index=False, encoding="utf-8-sig")
    print(f"[Write] {OUT_AUDIT_PEAKS}")

    thr = {
        "test_peak_threshold_p90": float(p90),
        "n_peak": int(n_peak),
    }
    OUT_AUDIT_THRESH.write_text(json.dumps(thr, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {OUT_AUDIT_THRESH}")


def main():
    pred_path = pick_pred_file(OUTPUTS_DIR)

    print("=" * 80)
    print("Figure: Fig08 (Holdout predictions: LR/RF vs Actual)")
    print(f"Input: {pred_path}")
    print(f"Output: {OUT_FIG}")
    print(f"Outputs: {OUTPUTS_DIR}")
    print(f"Audits: {AUDITS_DIR}")
    print("=" * 80)

    df = pd.read_csv(pred_path, encoding="utf-8-sig")
    d, actual_col, model_cols = unify_columns(df)

    p90 = float(d[actual_col].quantile(0.90))
    n_peak = int((d[actual_col] >= p90).sum())

    metrics = compute_metrics(d, actual_col, model_cols)
    metrics["test_peak_threshold_p90"] = float(p90)
    metrics["n_peak"] = int(n_peak)
    metrics["input_file"] = str(pred_path.name)
    metrics["models"] = [m for m, _ in model_cols]
    OUT_METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {OUT_METRICS}")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(d["week_start"], d[actual_col], label="Actual")

    for name, col in model_cols:
        label = name
        if pred_path.name.startswith("fig08_season"):
            label = f"{name} (drivers+season)"
        else:
            label = f"{name} (drivers)"
        ax.plot(d["week_start"], d[col], label=label)

    peaks = d.loc[d[actual_col] >= p90].copy()
    ax.scatter(peaks["week_start"], peaks[actual_col], s=28, label="Peak weeks (p90 in test)")

    annotate_top_k_text(
        ax,
        d,
        "week_start",
        actual_col,
        k=2,
        offsets=[(-30, -10), (0, 12)],
    )

    ax.set_title("Fig08 - Holdout: Actual vs LR/RF (Drivers)")
    ax.set_xlabel("Week start (test period)")
    ax.set_ylabel("Revenue")
    style_time_axis_dense(ax, x_minor_weeks=2, y_major_step=50000)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=200)
    plt.close(fig)
    print(f"[Write] {OUT_FIG}")

    write_audits(d, actual_col, p90, n_peak)

    print(f"[Peak] threshold p90 = {p90:,.2f} (n_peak={n_peak})")
    print("[OK] Fig08 generated.")


if __name__ == "__main__":
    main()
