import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"/")
PANEL_PATH = ROOT / "data" / "processed" / "weekly_panel.parquet"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def main():
    g = pd.read_parquet(PANEL_PATH).sort_values("week_start").reset_index(drop=True)
    g["week_start"] = pd.to_datetime(g["week_start"])

    # YoY growth (weekly): (R_t / R_{t-52}) - 1
    g["rev_lag52"] = g["revenue"].shift(52)
    g["yoy_52w"] = g["revenue"] / g["rev_lag52"] - 1.0

    d = g.dropna(subset=["yoy_52w"]).copy()

    fig, ax = plt.subplots()
    ax.plot(d["week_start"], d["yoy_52w"],color="C1")
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Week start")
    ax.set_ylabel("YoY growth (52-week)")
    ax.set_title("Fig05 - Weekly YoY Growth (52-week lag)")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig05.png", dpi=200)
    plt.close()

    print("Saved:", FIG_DIR / "fig05.png")

if __name__ == "__main__":
    main()
