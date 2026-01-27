from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "data").exists() and (p / "scripts").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root (folder containing /data and /scripts).")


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
        if "week_start" in df.columns:
            df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
        return df

    raise FileNotFoundError(
        "Weekly panel not found. Expected one of:\n"
        f"  - {IN_PANEL_PARQUET}\n"
        f"  - {IN_PANEL_CSV}\n"
        "Please run ETL first (scripts/etl/02_build_weekly_panel.py)."
    )


def main() -> None:
    print("=" * 80)
    print("Figure: Fig04 (Revenue histogram + p01/p99 thresholds)")
    print(f"Input: {IN_PANEL_PARQUET} (fallback {IN_PANEL_CSV})")
    print(f"Output: {FIG_DIR / 'fig04.png'}")
    print("=" * 80)

    df = load_weekly_panel()
    if "revenue" not in df.columns:
        raise ValueError("weekly_panel missing required column: revenue")

    rev = pd.to_numeric(df["revenue"], errors="coerce").dropna()
    if rev.empty:
        raise ValueError("revenue column is empty after numeric conversion.")

    p01 = float(rev.quantile(0.01))
    p99 = float(rev.quantile(0.99))

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(11, 5.5))

    # Histogram (leave default style; bars will use default color close to C00)
    ax.hist(rev, bins=20, alpha=0.9)

    # Threshold lines: avoid colors similar to C00 (blue)
    c_p01 = "C01"  # orange
    c_p99 = "C04"  # purple

    ax.axvline(
        p01,
        linestyle="--",
        linewidth=2,
        color=c_p01,
        label=f"p01 = {p01:,.0f}",
    )
    ax.axvline(
        p99,
        linestyle="--",
        linewidth=2,
        color=c_p99,
        label=f"p99 = {p99:,.0f}",
    )

    ax.set_title("Fig04 - Weekly Revenue Distribution with p01/p99 Extreme Thresholds")
    ax.set_xlabel("Weekly revenue")
    ax.set_ylabel("Count")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)

    # Legend contains the numeric values; no in-plot text labels
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    out_path = FIG_DIR / "fig04.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"[Fig04] p01={p01:,.2f} ; p99={p99:,.2f}")
    print(f"[Write] {out_path}")
    print("\n[OK] Fig04 generated.")


if __name__ == "__main__":
    main()
