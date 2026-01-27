from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(8):
        if (p / "data").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root (folder containing /data).")


def smape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred) + eps) / 2.0
    return float(np.mean(np.abs(y_true - y_pred) / denom))


def load_weekly_panel(processed_dir: Path) -> pd.DataFrame:
    pqt = processed_dir / "weekly_panel.parquet"
    csv = processed_dir / "weekly_panel.csv"
    if pqt.exists():
        df = pd.read_parquet(pqt)
    elif csv.exists():
        df = pd.read_csv(csv, encoding="utf-8-sig")
    else:
        raise FileNotFoundError(f"weekly_panel not found in {processed_dir}")
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df = df.dropna(subset=["week_start"]).sort_values("week_start").reset_index(drop=True)
    return df


def add_lags(df: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    d = df.copy()
    d["revenue_lag1"] = d["revenue"].shift(lag)
    d["orders_lag1"] = d["orders"].shift(lag)
    d["aov_lag1"] = d["aov"].shift(lag)
    d["active_customers_lag1"] = d["active_customers"].shift(lag)
    d = d.dropna(subset=["revenue_lag1", "orders_lag1", "aov_lag1", "active_customers_lag1", "revenue"]).copy()
    return d


def time_holdout_split(d: pd.DataFrame, test_weeks: int = 20):
    if len(d) <= test_weeks + 5:
        raise ValueError(f"Not enough rows for holdout: n={len(d)}, test_weeks={test_weeks}")
    train = d.iloc[:-test_weeks].copy()
    test = d.iloc[-test_weeks:].copy()
    return train, test


def eval_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    s_mape = smape(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "sMAPE": s_mape}


def main(test_weeks: int = 20, lag: int = 1, rf_seed: int = 42):
    root = find_project_root(Path(__file__))
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    out_pred = processed / "fig08_predictions.csv"
    out_metrics = processed / "fig08_metrics.json"

    print("=" * 80)
    print("Modeling: Fig08 predictions (LR drivers vs RF drivers, chronological holdout)")
    print(f"Input: {processed / 'weekly_panel.parquet'} (fallback {processed / 'weekly_panel.csv'})")
    print(f"Output: {out_pred}")
    print("=" * 80)

    df = load_weekly_panel(processed)

    required = ["revenue", "orders", "aov", "active_customers"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"weekly_panel missing columns: {miss}")

    d = add_lags(df, lag=lag)
    train, test = time_holdout_split(d, test_weeks=test_weeks)

    feat_cols = ["revenue_lag1", "orders_lag1", "aov_lag1", "active_customers_lag1"]

    Xtr = train[feat_cols].values
    ytr = train["revenue"].values
    Xte = test[feat_cols].values
    yte = test["revenue"].values

    lr = LinearRegression()
    lr.fit(Xtr, ytr)
    lr_pred = lr.predict(Xte)

    rf = RandomForestRegressor(
        n_estimators=400,
        random_state=rf_seed,
        min_samples_leaf=2,
        n_jobs=-1
    )
    rf.fit(Xtr, ytr)
    rf_pred = rf.predict(Xte)

    m_lr = eval_metrics(yte, lr_pred)
    m_rf = eval_metrics(yte, rf_pred)

    print("[Metrics] (test)")
    print(f"  - LR  : RMSE={m_lr['RMSE']:,.3f}  sMAPE={m_lr['sMAPE']:.4f}")
    print(f"  - RF  : RMSE={m_rf['RMSE']:,.3f}  sMAPE={m_rf['sMAPE']:.4f}")

    out = test[["week_start", "revenue"]].copy()
    out["lr_pred"] = lr_pred
    out["rf_pred"] = rf_pred
    out["lr_residual"] = out["revenue"] - out["lr_pred"]
    out["rf_residual"] = out["revenue"] - out["rf_pred"]

    out["week_start"] = out["week_start"].dt.strftime("%Y-%m-%d")
    out.to_csv(out_pred, index=False, encoding="utf-8-sig")
    print(f"[Write] {out_pred}")

    payload = {
        "test_weeks": test_weeks,
        "lag_weeks": lag,
        "features": feat_cols,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "LR": m_lr,
        "RF": m_rf,
        "rf_params": {
            "n_estimators": 400,
            "min_samples_leaf": 2,
            "random_state": rf_seed
        }
    }
    out_metrics.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {out_metrics}")

    print("[OK] Fig08 prediction data generated.")


if __name__ == "__main__":
    main(test_weeks=20, lag=1, rf_seed=42)
