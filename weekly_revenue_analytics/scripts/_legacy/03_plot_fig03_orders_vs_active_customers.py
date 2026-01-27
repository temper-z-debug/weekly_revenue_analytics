from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# =========================
# Paths
# =========================
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[1]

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
        "Please run: python scripts/02_build_weekly_panel.py"
    )


def style_time_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")


# =========================
# Fig03
# =========================
def fig03_orders_vs_active_customers(df: pd.DataFrame, out_path: Path) -> None:
    d = df.sort_values("week_start").copy()

    # basic sanity
    if d["orders"].isna().any() or d["active_customers"].isna().any():
        d = d.dropna(subset=["orders", "active_customers"]).copy()

    corr = float(d["orders"].corr(d["active_customers"]))

    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax2 = ax1.twinx()

    ax1.plot(d["week_start"], d["orders"], label="Orders")
    ax2.plot(d["week_start"], d["active_customers"], label="Active customers")

    ax1.set_title("Fig03 - Orders vs Active Customers (Dual Axis)")
    ax1.set_xlabel("Week start")
    ax1.set_ylabel("Orders")
    ax2.set_ylabel("Active customers")

    style_time_axis(ax1)

    # legend: combine handles from both axes
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="best")

    # print a statistic for report reference
    print(f"[Fig03] corr(orders, active_customers) = {corr:.4f}")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_path}")


def main() -> None:
    print("=" * 80)
    print("EDA Figure: Fig03")
    print(f"Input: {IN_PANEL_PARQUET} (fallback {IN_PANEL_CSV})")
    print(f"Output dir: {FIG_DIR}")
    print("=" * 80)

    df = load_weekly_panel()
    required = ["week_start", "orders", "active_customers"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"weekly_panel missing required columns: {missing}")

    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df = df.loc[df["week_start"].notna()].copy()

    fig03_orders_vs_active_customers(df, FIG_DIR / "fig03.png")

    print("\n[OK] Fig03 generated.")


if __name__ == "__main__":
    main()
