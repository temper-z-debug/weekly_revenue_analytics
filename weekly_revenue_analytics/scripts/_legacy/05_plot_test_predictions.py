import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"/")
PRED_PATH = ROOT / "data" / "processed" / "weekly_predictions.csv"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(PRED_PATH)
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df.sort_values("week_start")

    # 计算残差，找误差最大的周（用于标注）
    df["abs_err_lr"] = (df["revenue"] - df["lr_pred"]).abs()
    worst = df.sort_values("abs_err_lr", ascending=False).head(3)

    plt.figure()
    plt.plot(df["week_start"], df["revenue"], label="Actual")
    plt.plot(df["week_start"], df["lr_pred"], label="Linear Regression")
    plt.plot(df["week_start"], df["rf_pred"], label="Random Forest")

    # 标注最差的3个点（通常是极端周/Q4）
    for _, r in worst.iterrows():
        plt.annotate(
            r["week_start"].strftime("%Y-%m-%d"),
            (r["week_start"], r["revenue"])
        )

    plt.xlabel("Week start")
    plt.ylabel("Revenue")
    plt.title("Test Period: Actual vs Predictions (Weekly Revenue)")
    plt.legend()
    plt.tight_layout()
    out = FIG_DIR / "fig_test_actual_vs_pred.png"
    plt.savefig(out, dpi=200)
    plt.close()

    print("Saved:", out)
    print("Worst 3 LR absolute errors:")
    print(worst[["week_start","revenue","lr_pred","abs_err_lr"]].to_string(index=False))

if __name__ == "__main__":
    main()
