from __future__ import annotations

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
    raise RuntimeError("Cannot find project root (folder containing /data).")


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = find_project_root(THIS_FILE)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASETS_DIR = PROCESSED_DIR / "datasets"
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


def annotate_rows(
    ax,
    rows: pd.DataFrame,
    x_col: str,
    y_col: str,
    fmt: str,
    offsets: list[tuple[int, int]] | None = None,
):
    if rows.empty:
        return

    rows2 = rows.copy().reset_index(drop=True)

    # default offsets if not provided
    if offsets is None or len(offsets) == 0:
        offsets = [(0, 12)] * len(rows2)

    for i, r in rows2.iterrows():
        x = pd.to_datetime(r[x_col])
        y = float(r[y_col])

        dx, dy = offsets[i] if i < len(offsets) else offsets[-1]

        ax.annotate(
            fmt.format(date=str(x.date()), val=y),
            xy=(x, y),
            xycoords="data",
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            ha="center",
            va="bottom",
        )


def main() -> None:
    print("=" * 80)
    print("Figure: Fig05 (Extreme weeks highlighted on time series)")
    print(f"Input: {IN_PANEL_PARQUET} (fallback {IN_PANEL_CSV})")
    print(f"Output: {FIG_DIR / 'fig05.png'}")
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

    p01 = float(d["revenue"].quantile(0.01))
    p99 = float(d["revenue"].quantile(0.99))

    left_tail = d.loc[d["revenue"] <= p01].copy()
    right_tail = d.loc[d["revenue"] >= p99].copy()

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(d["week_start"], d["revenue"], label="Weekly revenue")

    if not left_tail.empty:
        ax.scatter(left_tail["week_start"], left_tail["revenue"], s=30, label="Extreme low (<=p01)")
    if not right_tail.empty:
        ax.scatter(right_tail["week_start"], right_tail["revenue"], s=30, label="Extreme high (>=p99)")

    ax.set_title("Fig05 - Extreme Weeks Highlighted (p01/p99)")
    ax.set_xlabel("Week start")
    ax.set_ylabel("Revenue")
    style_time_axis(ax)
    ax.legend(loc="best")

    top2 = d.nlargest(2, "revenue")
    bottom2 = d.nsmallest(2, "revenue")

    TOP2_OFFSETS = [(-35, -10), (-20, 12)]
    BOTTOM2_OFFSETS = [(35, -10), (30, -18)]

    annotate_rows(ax, top2, "week_start", "revenue", fmt="{date}\n{val:,.0f}", offsets=TOP2_OFFSETS)
    annotate_rows(ax, bottom2, "week_start", "revenue", fmt="{date}\n{val:,.0f}", offsets=BOTTOM2_OFFSETS)

    out_path = FIG_DIR / "fig05.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"[Fig05] p01={p01:,.2f} (n_low={len(left_tail)}) ; p99={p99:,.2f} (n_high={len(right_tail)})")
    print(f"[Write] {out_path}")
    print("\n[OK] Fig05 generated.")


if __name__ == "__main__":
    main()
