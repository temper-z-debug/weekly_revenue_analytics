import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"/")
PRED_PATH = ROOT / "data" / "processed" / "weekly_predictions_with_drivers.csv"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(PRED_PATH)
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df.sort_values("week_start")

    # 标注峰值周（test period top 10%）
    thr = df["revenue"].quantile(0.90)
    peaks = df[df["revenue"] >= thr].copy()

    plt.figure()
    plt.plot(df["week_start"], df["revenue"], label="Actual")
    plt.plot(df["week_start"], df["lr_pred"], label="LR (lagged drivers)")

    for _, r in peaks.iterrows():
        plt.annotate(r["week_start"].strftime("%Y-%m-%d"),
                     (r["week_start"], r["revenue"]))

    plt.xlabel("Week start")
    plt.ylabel("Revenue")
    plt.title("Test Period: Actual vs LR Predictions (Lagged Drivers)")
    plt.legend()
    plt.tight_layout()
    out = FIG_DIR / "fig_test_actual_vs_lr_drivers.png"
    plt.savefig(out, dpi=200)
    plt.close()

    print("Saved:", out)
    print("peak threshold:", thr)
    print(peaks[["week_start","revenue","lr_pred"]].sort_values("revenue", ascending=False).to_string(index=False))

if __name__ == "__main__":
    main()
