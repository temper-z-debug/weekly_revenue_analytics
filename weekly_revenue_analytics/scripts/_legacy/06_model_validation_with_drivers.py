import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(r"/")
PANEL_PATH = ROOT / "data" / "processed" / "weekly_panel.parquet"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS_PATH = OUT_DIR / "model_metrics_weekly_with_drivers.csv"
PRED_PATH = OUT_DIR / "weekly_predictions_with_drivers.csv"

def smape(y_true, y_pred, eps=1e-9):
    denom = (np.abs(y_true) + np.abs(y_pred) + eps) / 2.0
    return np.mean(np.abs(y_true - y_pred) / denom)

def eval_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "sMAPE": smape(y_true, y_pred)}

def make_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("week_start").reset_index(drop=True).copy()

    # seasonality (month cyclic)
    g["month"] = g["week_start"].dt.month
    g["month_sin"] = np.sin(2 * np.pi * g["month"] / 12.0)
    g["month_cos"] = np.cos(2 * np.pi * g["month"] / 12.0)

    # revenue lags
    g["lag_1_rev"] = g["revenue"].shift(1)
    g["lag_4_rev"] = g["revenue"].shift(4)

    # driver lags (NO leakage)
    g["lag_1_orders"] = g["orders"].shift(1)
    g["lag_4_orders"] = g["orders"].shift(4)

    g["lag_1_active"] = g["active_customers"].shift(1)
    g["lag_4_active"] = g["active_customers"].shift(4)

    g["lag_1_aov"] = g["aov"].shift(1)
    g["lag_4_aov"] = g["aov"].shift(4)

    g = g.dropna().reset_index(drop=True)
    return g

def peak_error_summary(test_df: pd.DataFrame, pred_col: str):
    # peak weeks defined as top 10% revenue within test period
    thr = test_df["revenue"].quantile(0.90)
    peaks = test_df.loc[test_df["revenue"] >= thr].copy()
    peaks["abs_err"] = (peaks["revenue"] - peaks[pred_col]).abs()
    peaks["under_pred"] = (peaks[pred_col] < peaks["revenue"])
    return {
        "peak_thr": float(thr),
        "n_peaks": int(len(peaks)),
        "peak_MAE": float(peaks["abs_err"].mean()) if len(peaks) else np.nan,
        "peak_under_pred_rate": float(peaks["under_pred"].mean()) if len(peaks) else np.nan,
    }

def main():
    g = pd.read_parquet(PANEL_PATH)
    g["week_start"] = pd.to_datetime(g["week_start"])
    g = make_features(g)

    test_size = 20
    train = g.iloc[:-test_size].copy()
    test = g.iloc[-test_size:].copy()

    X_cols = [
        "lag_1_rev","lag_4_rev","month_sin","month_cos",
        "lag_1_orders","lag_4_orders",
        "lag_1_active","lag_4_active",
        "lag_1_aov","lag_4_aov"
    ]

    X_train, y_train = train[X_cols], train["revenue"]
    X_test, y_test = test[X_cols], test["revenue"]

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)

    rf = RandomForestRegressor(
        n_estimators=500,
        random_state=42,
        min_samples_leaf=2
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    metrics = []
    metrics.append({"Model": "LinearRegression_drivers", **eval_metrics(y_test, lr_pred), **peak_error_summary(test.assign(lr_pred=lr_pred), "lr_pred")})
    metrics.append({"Model": "RandomForest_drivers", **eval_metrics(y_test, rf_pred), **peak_error_summary(test.assign(rf_pred=rf_pred), "rf_pred")})

    mdf = pd.DataFrame(metrics).sort_values("RMSE")
    mdf.to_csv(METRICS_PATH, index=False)
    print("Saved metrics:", METRICS_PATH)
    print(mdf.to_string(index=False))

    pred_df = test[["week_start","revenue"]].copy()
    pred_df["lr_pred"] = lr_pred
    pred_df["rf_pred"] = rf_pred
    pred_df.to_csv(PRED_PATH, index=False)
    print("Saved predictions:", PRED_PATH)
    print(pred_df.head())

if __name__ == "__main__":
    main()
