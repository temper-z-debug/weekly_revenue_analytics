from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scripts.utils.common import init_paths, load_weekly_panel as _load_weekly_panel



THIS_FILE = Path(__file__).resolve()
P = init_paths(THIS_FILE)

PROJECT_ROOT = P.root
PROCESSED_DIR = P.processed
DATASETS_DIR = P.datasets
AUDITS_DIR = P.audits
OUTPUTS_DIR = P.outputs
PARAMS_DIR = P.params
SIM_DIR = P.sim
LEGACY_DIR = P.legacy
FIG_DIR = P.figures

IN_PANEL_PARQUET = P.weekly_panel_parquet
IN_PANEL_CSV = P.weekly_panel_csv

def load_weekly_panel():
    return _load_weekly_panel(P)


def style_time_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")


def annotate_top_k_text(ax, d: pd.DataFrame, x_col: str, y_col: str, k: int = 2):
    top = d.nlargest(k, y_col).copy().reset_index(drop=True)

    OFFSETS = [
        (-30, -5),
        (-15, 5),
    ]

    for i, r in top.iterrows():
        x = pd.to_datetime(r[x_col])
        y = float(r[y_col])

        # k>len(OFFSETS) 时兜底复用最后一套
        dx, dy = OFFSETS[i] if i < len(OFFSETS) else OFFSETS[-1]

        ax.annotate(
            f"{str(x.date())}\n{y:,.0f}",
            xy=(x, y),
            xycoords="data",
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            ha="center",
            va="bottom",
        )



def write_audit_fig01(d: pd.DataFrame, p90: float) -> None:
    extreme = d.loc[d["revenue"] >= p90, ["week_start", "revenue"]].copy()
    extreme["flag"] = "high_p90"
    extreme = extreme.sort_values("week_start")

    out_csv = AUDITS_DIR / "fig01_extreme_weeks.csv"
    extreme.to_csv(out_csv, index=False, encoding="utf-8-sig")

    out_json = AUDITS_DIR / "fig01_thresholds.json"
    out_json.write_text(
        json.dumps({"p90": float(p90), "n_high": int(len(extreme))}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[Write] {out_csv}")
    print(f"[Write] {out_json}")


def main() -> None:
    print("=" * 80)
    print("Figure: Fig01 (Weekly revenue + MA4)")
    print(f"Input: {IN_PANEL_PARQUET} (fallback {IN_PANEL_CSV})")
    print(f"Output: {FIG_DIR / 'fig01.png'}")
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
    d = d.loc[d["week_start"].notna() & d["revenue"].notna()].sort_values("week_start")
    d["revenue_ma4"] = d["revenue"].rolling(window=4, min_periods=1).mean()

    p90 = float(d["revenue"].quantile(0.90))
    extreme = d.loc[d["revenue"] >= p90].copy()

    write_audit_fig01(d, p90=p90)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(d["week_start"], d["revenue"], label="Weekly revenue")
    ax.plot(d["week_start"], d["revenue_ma4"], label="MA4 (4-week)")
    ax.scatter(extreme["week_start"], extreme["revenue"], s=28, label="Extreme weeks (top decile)")

    ax.set_title("Fig01 - Weekly Revenue with 4-Week Moving Average (MA4)")
    ax.set_xlabel("Week start")
    ax.set_ylabel("Revenue")
    style_time_axis(ax)
    ax.legend(loc="best")
    annotate_top_k_text(ax, d, "week_start", "revenue", k=2)

    out_path = FIG_DIR / "fig01.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"[Fig01] revenue p90 threshold = {p90:,.2f} (n_extreme={len(extreme)})")
    print(f"[Write] {out_path}")
    print("\n[OK] Fig01 generated.")


if __name__ == "__main__":
    main()
