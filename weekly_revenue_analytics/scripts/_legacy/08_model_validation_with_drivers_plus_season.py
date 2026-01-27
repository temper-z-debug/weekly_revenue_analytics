import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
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

# 仅用于保存图片，不影响你原有 csv 输出
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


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


# -----------------------
# 仅绘图相关：统一日期轴 + 网格线 + 手动标注(textx/texty)
# -----------------------
def _format_date_axis(ax, interval_months=2, rotation=0):
    # major：显示标签（每 interval_months 月）
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval_months))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # minor：每月都有刻度，用于竖向网格线，但不显示文字
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    ax.tick_params(axis="x", which="major", rotation=rotation)
    ax.tick_params(axis="x", which="minor", labelbottom=False, length=0)


def _style_axis(ax, grid=True):
    if not grid:
        return
    ax.grid(False)

    # X：major + minor(月度)网格线，满足“中间月份不显示字但要竖线”
    ax.grid(True, which="major", axis="x", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.grid(True, which="minor", axis="x", linestyle=":",  linewidth=0.8, alpha=0.45)

    # Y：正常 major/minor
    ax.grid(True, which="major", axis="y", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.grid(True, which="minor", axis="y", linestyle=":",  linewidth=0.6, alpha=0.25)


def plot_test_actual_vs_preds(pred_df: pd.DataFrame, outpath: Path,
                             show_cols=("lr_pred", "rf_pred"),
                             interval_months=1):
    """
    pred_df: test period的预测表（week_start, revenue, lr_pred, rf_pred）
    show_cols: 你想画哪些预测列（默认画 lr_pred + rf_pred）
    interval_months: x轴主标签每隔几个月显示一次（测试期短的话建议 1）
    """
    df = pred_df.copy()
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df.sort_values("week_start")  # 时间序列必须排序；只影响连线顺序，不改数据

    fig, ax = plt.subplots(figsize=(11, 5))

    # Actual
    ax.plot(df["week_start"], df["revenue"], linewidth=2, label="Actual")

    # Predictions
    label_map = {
        "lr_pred": "LR (drivers)",
        "rf_pred": "RF (drivers)",
    }
    for c in show_cols:
        if c in df.columns:
            ax.plot(df["week_start"], df[c], linewidth=2, label=label_map.get(c, c))

    ax.set_title("Test Period: Actual vs Predictions (With Drivers)")
    ax.set_xlabel("Week start")
    ax.set_ylabel("Revenue")

    _format_date_axis(ax, interval_months=interval_months, rotation=0)
    _style_axis(ax, grid=True)
    ax.legend(loc="upper left")

    # --- 手动标注：你自己调 textx_days/texty（数据坐标） ---
    # key: YYYY-MM-DD（对应 week_start）
    # value: textx_days(天偏移), texty(Revenue单位偏移), which("revenue"/"lr_pred"/"rf_pred")
    manual_offsets = {
        # 示例（你自己填）：
        # "2011-11-14": {"textx_days": -20, "texty": 60000, "which": "revenue"},
        # "2011-12-05": {"textx_days": -10, "texty": 80000, "which": "revenue"},
    }

    for key, cfg in manual_offsets.items():
        x = pd.to_datetime(key)
        row = df[df["week_start"] == x]
        if row.empty:
            continue

        which = cfg.get("which", "revenue")
        if which not in df.columns:
            which = "revenue"

        y = float(row[which].iloc[0])
        textx = x + pd.Timedelta(days=int(cfg.get("textx_days", 10)))
        texty = y + float(cfg.get("texty", 30000))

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
    metrics.append({
        "Model": "LinearRegression_drivers",
        **eval_metrics(y_test, lr_pred),
        **peak_error_summary(test.assign(lr_pred=lr_pred), "lr_pred")
    })
    metrics.append({
        "Model": "RandomForest_drivers",
        **eval_metrics(y_test, rf_pred),
        **peak_error_summary(test.assign(rf_pred=rf_pred), "rf_pred")
    })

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

    # -----------------------
    # 新增：出图（不影响你原有输出）
    # -----------------------
    plot_test_actual_vs_preds(
        pred_df,
        FIG_DIR / "fig_test_actual_vs_lr_rf_drivers.png",
        show_cols=("lr_pred", "rf_pred"),
        interval_months=1  # 测试期短，用 1 最清晰；你也可以改 2
    )


if __name__ == "__main__":
    main()
