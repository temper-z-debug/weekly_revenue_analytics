from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# =========================
# Root resolver (robust to folder moves)
# =========================
def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(8):
        if (p / "data").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root (folder containing /data).")


# =========================
# Paths
# =========================
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = find_project_root(THIS_FILE)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IN_PANEL_PARQUET = PROCESSED_DIR / "weekly_panel.parquet"
IN_PANEL_CSV = PROCESSED_DIR / "weekly_panel.csv"

FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# IO
# =========================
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


# =========================
# Plot helpers
# =========================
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
    dx_days: int = 0,
    dy_frac: float = 0.03,
    text_fmt: str = "{date}\n{val:,.0f}",
):
    """
    Always use ax.text(x, y, ...) for annotation (your requirement).
    dx_days: horizontal shift in days
    dy_frac: vertical offset as fraction of max(y)
    """
    top = d.nlargest(k, y_col).copy()
    y_max = float(d[y_col].max())
    dy = y_max * dy_frac

    for _, r in top.iterrows():
        x = pd.to_datetime(r[x_col])
        y = float(r[y_col])

        tx = x + pd.Timedelta(days=dx_days)
        ty = y + dy

        ax.text(
            tx,
            ty,
            text_fmt.format(date=str(x.date()), val=y),
            fontsize=9,
            ha="center",
            va="bottom",
        )


# =========================
# Fig01
# =========================
def fig01_weekly_revenue_ma4(df: pd.DataFrame, out_path: Path) -> None:
    d = df.sort_values("week_start").copy()
    d["revenue_ma4"] = d["revenue"].rolling(window=4, min_periods=1).mean()

    thr = float(d["revenue"].quantile(0.90))
    extreme = d.loc[d["revenue"] >= thr].copy()

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(d["week_start"], d["revenue"], label="Weekly revenue")
    ax.plot(d["week_start"], d["revenue_ma4"], label="MA4 (4-week)")

    ax.scatter(
        extreme["week_start"],
        extreme["revenue"],
        s=28,
        label="Extreme weeks (top decile)",
    )

    ax.set_title("Fig01 - Weekly Revenue with 4-Week Moving Average (MA4)")
    ax.set_xlabel("Week start")
    ax.set_ylabel("Revenue")

    style_time_axis(ax)
    ax.legend(loc="best")

    annotate_top_k_text(
        ax=ax,
        d=d,
        x_col="week_start",
        y_col="revenue",
        k=2,
        dx_days=0,
        dy_frac=0.03,
        text_fmt="{date}\n{val:,.0f}",
    )

    print(f"[Fig01] revenue p90 threshold = {thr:,.2f} (n_extreme={len(extreme)})")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_path}")


# =========================
# Fig02
# =========================
def fig02_weekly_aov_ma4(df: pd.DataFrame, out_path: Path) -> None:
    d = df.sort_values("week_start").copy()
    d["aov_ma4"] = d["aov"].rolling(window=4, min_periods=1).mean()

    thr = float(d["aov"].quantile(0.90))
    peak = d.loc[d["aov"] >= thr].copy()

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(d["week_start"], d["aov"], label="Weekly AOV")
    ax.plot(d["week_start"], d["aov_ma4"], label="MA4 (4-week)")

    ax.scatter(
        peak["week_start"],
        peak["aov"],
        s=28,
        label="Peak AOV weeks (top decile)",
    )

    ax.set_title("Fig02 - Weekly AOV with 4-Week Moving Average (MA4)")
    ax.set_xlabel("Week start")
    ax.set_ylabel("AOV (revenue / orders)")

    style_time_axis(ax)
    ax.legend(loc="best")

    annotate_top_k_text(
        ax=ax,
        d=d,
        x_col="week_start",
        y_col="aov",
        k=2,
        dx_days=0,
        dy_frac=0.03,
        text_fmt="{date}\n{val:,.2f}",
    )

    print(f"[Fig02] AOV p90 threshold = {thr:,.4f} (n_peak={len(peak)})")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_path}")


def main() -> None:
    print("=" * 80)
    print("Figures: Fig01–Fig02 (EDA overview)")
    print(f"Input: {IN_PANEL_PARQUET} (fallback {IN_PANEL_CSV})")
    print(f"Output dir: {FIG_DIR}")
    print("=" * 80)

    df = load_weekly_panel()
    required = ["week_start", "revenue", "orders", "items", "active_customers", "aov"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"weekly_panel missing required columns: {missing}")

    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df = df.loc[df["week_start"].notna()].copy()

    fig01_weekly_revenue_ma4(df, FIG_DIR / "fig01.png")
    fig02_weekly_aov_ma4(df, FIG_DIR / "fig02.png")

    print("\n[OK] Fig01–Fig02 generated.")


if __name__ == "__main__":
    main()
