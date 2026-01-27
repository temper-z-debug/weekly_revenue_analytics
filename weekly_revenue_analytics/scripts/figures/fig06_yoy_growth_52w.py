from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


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

IN_PANEL_PARQUET = DATASETS_DIR / "weekly_panel.parquet"
IN_PANEL_CSV = DATASETS_DIR / "weekly_panel.csv"

FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
AUDITS_DIR.mkdir(parents=True, exist_ok=True)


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


def style_time_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")


def main() -> None:
    out_fig = FIG_DIR / "fig06.png"
    out_points = AUDITS_DIR / "fig06_yoy_points.csv"
    out_summary = AUDITS_DIR / "fig06_yoy_summary.json"

    print("=" * 80)
    print("Figure: Fig06 (YoY growth, 52-week lag)")
    print(f"Input: {IN_PANEL_PARQUET} (fallback {IN_PANEL_CSV})")
    print(f"Output: {out_fig}")
    print(f"Audits: {AUDITS_DIR}")
    print("=" * 80)

    df = load_weekly_panel()

    required = ["week_start", "revenue"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"weekly_panel missing required columns: {missing}")

    d = df.copy()
    d["week_start"] = pd.to_datetime(d["week_start"], errors="coerce")
    d["revenue"] = pd.to_numeric(d["revenue"], errors="coerce")
    d = d.loc[d["week_start"].notna() & d["revenue"].notna()].sort_values("week_start").reset_index(drop=True)

    if len(d) < 53:
        raise ValueError(f"Need at least 53 weeks to compute 52-week YoY. Current n={len(d)}")

    d["revenue_lag52"] = d["revenue"].shift(52)
    d["yoy_52w"] = d["revenue"] / d["revenue_lag52"] - 1.0

    yoy = d.dropna(subset=["revenue_lag52", "yoy_52w"]).copy()

    # audits: points + summary
    yoy_out = yoy[["week_start", "revenue", "revenue_lag52", "yoy_52w"]].copy()
    yoy_out.to_csv(out_points, index=False, encoding="utf-8-sig")
    print(f"[Write] {out_points}")

    summary = {
        "n_total_weeks": int(len(d)),
        "n_yoy_points": int(len(yoy)),
        "excluded_first_52_weeks_by_design": int(52 if len(d) >= 52 else len(d)),
        "yoy_min": float(yoy["yoy_52w"].min()),
        "yoy_max": float(yoy["yoy_52w"].max()),
    }
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {out_summary}")

    # plot
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(yoy["week_start"], yoy["yoy_52w"], label="YoY growth (52-week lag)",color="C01")

    ax.axhline(0.0, linestyle="--", linewidth=1.0, label="0 baseline")
    ax.set_title("Fig06 - Weekly YoY Growth (52-Week Lag)")
    ax.set_xlabel("Week start")
    ax.set_ylabel("YoY growth (R_t / R_{t-52} - 1)")

    style_time_axis(ax)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)

    print(f"[Fig06] YoY sample size = {len(yoy)} (excluded first 52 weeks by design)")
    print(f"[Fig06] YoY min/max = {summary['yoy_min']:.4f} / {summary['yoy_max']:.4f}")
    print(f"[Write] {out_fig}")
    print("\n[OK] Fig06 generated.")


if __name__ == "__main__":
    main()
