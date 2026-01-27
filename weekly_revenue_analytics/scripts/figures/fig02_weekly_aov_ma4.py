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
AUDITS_DIR.mkdir(parents=True, exist_ok=True)

IN_PANEL_PARQUET = DATASETS_DIR / "weekly_panel.parquet"
IN_PANEL_CSV = DATASETS_DIR / "weekly_panel.csv"

FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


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


def annotate_top_k_text(
    ax,
    d: pd.DataFrame,
    x_col: str,
    y_col: str,
    k: int = 2,
    dy_frac: float = 0.03,
):
    top = d.nlargest(k, y_col).copy().reset_index(drop=True)
    dy = float(d[y_col].max()) * dy_frac

    OFFSETS = [
        {"dx_days": -40, "dy_mult": -1},  # 点1：向右 50 天，向下 10*dy
        {"dx_days": -30, "dy_mult": 0},   # 点2：向右 20 天，向上 6*dy
    ]

    for i, r in top.iterrows():
        x = pd.to_datetime(r[x_col])
        y = float(r[y_col])

        cfg = OFFSETS[i] if i < len(OFFSETS) else OFFSETS[-1]
        dx_days = cfg["dx_days"]
        dy_mult = cfg["dy_mult"]

        ax.text(
            x + pd.Timedelta(days=dx_days),
            y + dy_mult * dy,
            f"{str(x.date())}\n{y:,.2f}",
            fontsize=9,
            ha="center",
            va="bottom",
        )

def write_audit_fig02(d: pd.DataFrame, p90: float) -> None:
    peak = d.loc[d["aov"] >= p90, ["week_start", "aov"]].copy()
    peak["flag"] = "high_p90"
    peak = peak.sort_values("week_start")

    out_csv = AUDITS_DIR / "fig02_peak_weeks.csv"
    peak.to_csv(out_csv, index=False, encoding="utf-8-sig")

    out_json = AUDITS_DIR / "fig02_thresholds.json"
    out_json.write_text(
        json.dumps({"p90": float(p90), "n_high": int(len(peak))}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[Write] {out_csv}")
    print(f"[Write] {out_json}")


def main() -> None:
    print("=" * 80)
    print("Figure: Fig02 (Weekly AOV + MA4)")
    print(f"Input: {IN_PANEL_PARQUET} (fallback {IN_PANEL_CSV})")
    print(f"Output: {FIG_DIR / 'fig02.png'}")
    print(f"Audits: {AUDITS_DIR}")
    print("=" * 80)

    df = load_weekly_panel()
    required = ["week_start", "aov"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"weekly_panel missing required columns: {missing}")

    d = df.copy()
    d["week_start"] = pd.to_datetime(d["week_start"], errors="coerce")
    d["aov"] = pd.to_numeric(d["aov"], errors="coerce")
    d = d.loc[d["week_start"].notna() & d["aov"].notna()].sort_values("week_start")
    d["aov_ma4"] = d["aov"].rolling(window=4, min_periods=1).mean()

    p90 = float(d["aov"].quantile(0.90))
    peak = d.loc[d["aov"] >= p90].copy()

    write_audit_fig02(d, p90=p90)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(d["week_start"], d["aov"], label="Weekly AOV")
    ax.plot(d["week_start"], d["aov_ma4"], label="MA4 (4-week)")
    ax.scatter(peak["week_start"], peak["aov"], s=28, label="Peak AOV weeks (top decile)")

    ax.set_title("Fig02 - Weekly AOV with 4-Week Moving Average (MA4)")
    ax.set_xlabel("Week start")
    ax.set_ylabel("AOV (revenue / orders)")
    style_time_axis(ax)
    ax.legend(loc="best")
    annotate_top_k_text(ax, d, "week_start", "aov", k=2, dy_frac=0.03)

    out_path = FIG_DIR / "fig02.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"[Fig02] AOV p90 threshold = {p90:,.4f} (n_peak={len(peak)})")
    print(f"[Write] {out_path}")
    print("\n[OK] Fig02 generated.")


if __name__ == "__main__":
    main()
