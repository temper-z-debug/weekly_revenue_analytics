from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(8):
        if (p / "data").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root (folder containing /data).")


def choose_input(processed: Path) -> Path:
    p_season = processed / "fig08_season_predictions.csv"
    p_base = processed / "fig08_predictions.csv"
    if p_season.exists():
        return p_season
    if p_base.exists():
        return p_base
    raise FileNotFoundError("Missing fig08 predictions. Run scripts/models/fig08_* first.")


def annotate_top2(ax, d: pd.DataFrame, xcol: str, ycol: str):
    top = d.nlargest(2, ycol).copy()
    y_max = float(d[ycol].max())
    dy = 0.03 * y_max
    for _, r in top.iterrows():
        x = r[xcol]
        y = float(r[ycol])
        ax.text(x, y + dy, f"{x.date()}\n{y:,.0f}", ha="center", va="bottom", fontsize=9)


def main():
    root = find_project_root(Path(__file__))
    processed = root / "data" / "processed"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    in_path = choose_input(processed)
    out_fig = fig_dir / "fig08.png"

    print("=" * 80)
    print("Figure: Fig08 (Holdout predictions: LR/RF vs Actual)")
    print(f"Input: {in_path}")
    print(f"Output: {out_fig}")
    print("=" * 80)

    df = pd.read_csv(in_path, encoding="utf-8-sig")
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df = df.dropna(subset=["week_start"]).sort_values("week_start").reset_index(drop=True)

    need = ["revenue", "lr_pred", "rf_pred"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns in {in_path.name}: {miss}")

    p90 = float(df["revenue"].quantile(0.90))
    peaks = df[df["revenue"] >= p90].copy()

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(df["week_start"], df["revenue"], label="Actual")
    ax.plot(df["week_start"], df["lr_pred"], label="LR (drivers)")
    ax.plot(df["week_start"], df["rf_pred"], label="RF (drivers)")

    ax.scatter(peaks["week_start"], peaks["revenue"], s=28, label="Peak weeks (p90 in test)")
    annotate_top2(ax, df, "week_start", "revenue")

    ax.set_title("Fig08 - Holdout: Actual vs LR/RF (Drivers)")
    ax.set_xlabel("Week start (test period)")
    ax.set_ylabel("Revenue")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)

    print(f"[Peak] threshold p90 = {p90:,.2f} (n_peak={len(peaks)})")
    print(f"[Write] {out_fig}")
    print("[OK] Fig08 generated.")


if __name__ == "__main__":
    main()
