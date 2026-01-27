import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(r"/")

# 你原脚本这里有拼写问题：weekl_panel.parquet -> weekly_panel.parquet
PANEL_PATH = ROOT / "data" / "processed" / "weekly_panel.parquet"

OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)   # 你原来这里末尾多了个 s，会语法错误

METRICS_PATH = OUT_DIR / "model_metrics_weekly.csv"
PRED_PATH    = OUT_DIR / "weekly_predictions.csv"

# 图输出目录（只用于保存图片；不影响你原来的 csv 输出）
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def smape(y_true, y_pred, eps=1e-9):
    denom = (np.abs(y_true) + np.abs(y_pred) + eps) / 2.0
    return np.mean(np.abs(y_true - y_pred) / denom)


def make_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("week_start").reset_index(drop=True).copy()
    g["month"] = g["week_start"].dt.month
    g["month_sin"] = np.sin(2 * np.pi * g["month"] / 12.0)
    g["month_cos"] = np.cos(2 * np.pi * g["month"] / 12.0)

    g["lag_1_rev"] = g["revenue"].shift(1)
    g["lag_4_rev"] = g["revenue"].shift(4)

    # drop NA caused by lags
    g = g.dropna(subset=["lag_1_rev", "lag_4_rev"]).reset_index(drop=True)
    return g


def eval_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "sMAPE": smape(y_true, y_pred)}


# -----------------------
# 仅绘图相关：统一日期轴 + 网格线 + 手动标注
# -----------------------
def _format_date_axis(ax, interval_months=2, rotation=0):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval_months))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    ax.tick_params(axis="x", which="major", rotation=rotation)
    ax.tick_params(axis="x", which="minor", labelbottom=False, length=0)

def _style_axis(ax, grid=True):
    if not grid:
        return
    ax.grid(False)
    # X：major + monthly minor gridlines（你要的“中间月份不显示字但要有竖线”）
    ax.grid(True, which="major", axis="x", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.grid(True, which="minor", axis="x", linestyle=":",  linewidth=0.8, alpha=0.45)
    # Y：正常 major/minor
    ax.grid(True, which="major", axis="y", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.grid(True, which="minor", axis="y", linestyle=":",  linewidth=0.6, alpha=0.25)

def plot_predictions(pred_df: pd.DataFrame, outpath: Path):
    """
    pred_df: 你 main() 里保存的 pred_df（含 week_start, revenue, lr_pred, rf_pred, lr_log_pred, rf_log_pred）
    outpath: 图片输出路径
    """
    df = pred_df.copy()
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df.sort_values("week_start")

    fig, ax = plt.subplots(figsize=(11, 5))

    # 你可以按需要切换要展示的预测列；这里默认画 Actual vs LR
    ax.plot(df["week_start"], df["revenue"], linewidth=2, label="Actual")
    ax.plot(df["week_start"], df["lr_pred"], linewidth=2, label="LR pred")

    ax.set_title("Weekly Revenue: Actual vs Prediction (Test Holdout)")
    ax.set_xlabel("Week start")
    ax.set_ylabel("Revenue")

    _format_date_axis(ax, interval_months=2, rotation=0)
    _style_axis(ax, grid=True)
    ax.legend(loc="upper left")

    # --- 手动标注：你自己用 textx/texty 调位置（不做自动跳转） ---
    # key 用 YYYY-MM-DD；textx_days=水平偏移（天）；texty=纵向偏移（收入单位）
    manual_offsets = {
        # "2011-11-14": {"textx_days": -30, "texty": 80000},
        # "2011-12-05": {"textx_days": -10, "texty": 50000},
    }

    for key, cfg in manual_offsets.items():
        x = pd.to_datetime(key)
        row = df[df["week_start"] == x]
        if row.empty:
            continue
        y = float(row["revenue"].iloc[0])

        textx = x + pd.Timedelta(days=cfg["textx_days"])
        texty = y + cfg["texty"]

        ax.scatter([x], [y], s=60, zorder=4)
        ax.annotate(
            f"{key}\n{y:,.0f}",
            xy=(x, y),
            xytext=(textx, texty),
            textcoords="data",
            ha="left", va="bottom",
            fontsize=9,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0),
            arrowprops=dict(arrowstyle="-", linewidth=0.8, alpha=0.7),
            clip_on=True,
            zorder=5
        )

    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()
    print("Saved figure:", outpath)


def main():
    g = pd.read_parquet(PANEL_PATH)
    g["week_start"] = pd.to_datetime(g["week_start"])
    g = make_features(g)

    # time holdout: last 20 weeks
    test_size = 20
    train = g.iloc[:-test_size].copy()
    test = g.iloc[-test_size:].copy()

    X_cols = ["lag_1_rev", "lag_4_rev", "month_sin", "month_cos"]
    X_train, y_train = train[X_cols], train["revenue"]
    X_test, y_test   = test[X_cols], test["revenue"]

    # Baseline: Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)

    # Model: Random Forest (simple, controlled)
    rf = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=2
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    # Robustness: log1p target
    y_train_log = np.log1p(y_train)

    lr_log = LinearRegression()
    lr_log.fit(X_train, y_train_log)
    lr_log_pred = np.expm1(lr_log.predict(X_test))

    rf_log = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=2
    )
    rf_log.fit(X_train, y_train_log)
    rf_log_pred = np.expm1(rf_log.predict(X_test))

    metrics = []
    metrics.append({"Model": "LinearRegression", **eval_metrics(y_test, lr_pred)})
    metrics.append({"Model": "RandomForest", **eval_metrics(y_test, rf_pred)})
    metrics.append({"Model": "LinearRegression_log1p", **eval_metrics(y_test, lr_log_pred)})
    metrics.append({"Model": "RandomForest_log1p", **eval_metrics(y_test, rf_log_pred)})

    mdf = pd.DataFrame(metrics).sort_values("RMSE")
    mdf.to_csv(METRICS_PATH, index=False)
    print("Saved metrics:", METRICS_PATH)
    print(mdf)

    # save predictions for plotting/report
    pred_df = test[["week_start", "revenue"]].copy()
    pred_df["lr_pred"] = lr_pred
    pred_df["rf_pred"] = rf_pred
    pred_df["lr_log_pred"] = lr_log_pred
    pred_df["rf_log_pred"] = rf_log_pred
    pred_df.to_csv(PRED_PATH, index=False)
    print("Saved predictions:", PRED_PATH)
    print(pred_df.head())

    # --- 新增：出图（不影响你原有 csv 输出） ---
    plot_predictions(pred_df, FIG_DIR / "fig_pred_actual_vs_lr.png")


if __name__ == "__main__":
    main()
