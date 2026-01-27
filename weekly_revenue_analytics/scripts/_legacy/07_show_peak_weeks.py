import pandas as pd
from pathlib import Path

ROOT = Path(r"/")
p = ROOT / "data" / "processed" / "weekly_predictions_with_drivers.csv"

df = pd.read_csv(p)
df["week_start"] = pd.to_datetime(df["week_start"])

thr = df["revenue"].quantile(0.90)
peaks = df[df["revenue"] >= thr].copy()
peaks["lr_err"] = peaks["revenue"] - peaks["lr_pred"]
peaks["rf_err"] = peaks["revenue"] - peaks["rf_pred"]

print("peak threshold:", thr)
print(peaks[["week_start","revenue","lr_pred","rf_pred","lr_err","rf_err"]].sort_values("revenue", ascending=False).to_string(index=False))

if __name__ == "__main__":
    main()
