from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.utils.common import init_paths


def load_clean_transactions(datasets_dir: Path) -> pd.DataFrame:
    in_parquet = datasets_dir / "clean_transactions.parquet"
    in_csv = datasets_dir / "clean_transactions.csv"

    if in_parquet.exists():
        try:
            df = pd.read_parquet(in_parquet)
            return df
        except Exception as e:
            print(f"[WARN] Failed to read parquet ({type(e).__name__}: {e}). Falling back to CSV.")

    if in_csv.exists():
        df = pd.read_csv(in_csv, encoding="utf-8-sig")
        if "InvoiceDate" in df.columns:
            df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
        return df

    raise FileNotFoundError(
        "Clean transactions not found. Expected one of:\n"
        f"  - {in_parquet}\n"
        f"  - {in_csv}\n"
        "Please run scripts/etl/01_clean_transactions.py first."
    )


def compute_week_start(dt: pd.Series) -> pd.Series:
    d = pd.to_datetime(dt, errors="coerce")
    return (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.normalize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write_csv", action="store_true", help="Also write weekly_panel.csv (default: parquet only).")
    args = ap.parse_args()

    P = init_paths(Path(__file__).resolve())

    out_parquet = P.datasets / "weekly_panel.parquet"
    out_csv = P.datasets / "weekly_panel.csv"
    out_meta = P.audits / "weekly_panel_metadata.json"

    print("=" * 80)
    print("ETL Step 02: Build Weekly Panel")
    print(f"Input:  {P.datasets / 'clean_transactions.parquet'} (fallback {P.datasets / 'clean_transactions.csv'})")
    print(f"Output: {out_parquet}" + (" and weekly_panel.csv" if args.write_csv else ""))
    print("=" * 80)

    df = load_clean_transactions(P.datasets)

    required = ["InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "CustomerID"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"clean_transactions missing required columns: {missing}")

    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.loc[df["InvoiceDate"].notna()].copy()

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["revenue"] = (df["Quantity"] * df["UnitPrice"]).astype(float)

    df["week_start"] = compute_week_start(df["InvoiceDate"])

    # weekly aggregates
    weekly = (
        df.groupby("week_start", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            orders=("InvoiceNo", pd.Series.nunique),
            units=("Quantity", "sum"),  # clearer than "items"
        )
    )

    # active_customers: CustomerID non-null only
    active = (
        df.loc[df["CustomerID"].notna()]
        .groupby("week_start")["CustomerID"]
        .nunique()
        .rename("active_customers")
        .reset_index()
    )

    weekly = weekly.merge(active, on="week_start", how="left")
    weekly["active_customers"] = weekly["active_customers"].fillna(0).astype(int)

    # aov
    weekly["aov"] = weekly["revenue"] / weekly["orders"]
    weekly["aov"] = weekly["aov"].replace([float("inf"), float("-inf")], pd.NA).astype(float)

    weekly = weekly.sort_values("week_start").reset_index(drop=True)

    weekly.to_parquet(out_parquet, index=False)
    print(f"[Write] {out_parquet}")

    if args.write_csv:
        weekly.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"[Write] {out_csv}")

    # metadata / audit
    total_rev_weekly = float(weekly["revenue"].sum())
    total_rev_tx = float(df["revenue"].sum())

    # continuity audit (optional but useful)
    if len(weekly) >= 2:
        min_w = weekly["week_start"].min()
        max_w = weekly["week_start"].max()
        expected_weeks = int(((max_w - min_w).days // 7) + 1)
        missing_weeks = expected_weeks - int(len(weekly))
    else:
        expected_weeks = int(len(weekly))
        missing_weeks = 0

    meta = {
        "n_weeks": int(len(weekly)),
        "week_start_min": str(weekly["week_start"].min().date()) if len(weekly) else None,
        "week_start_max": str(weekly["week_start"].max().date()) if len(weekly) else None,
        "expected_weeks_if_continuous": expected_weeks,
        "missing_weeks": missing_weeks,
        "columns": list(weekly.columns),
        "definitions": {
            "week_start": "Monday-based week start derived from InvoiceDate (normalized date).",
            "revenue": "sum(Quantity * UnitPrice) per week",
            "orders": "nunique(InvoiceNo) per week",
            "units": "sum(Quantity) per week (Quantity>0 enforced in cleaning step)",
            "active_customers": "nunique(CustomerID) per week; missing CustomerID excluded from this count, but revenue is retained",
            "aov": "revenue / orders per week",
        },
        "revenue_sum_clean_transactions": total_rev_tx,
        "revenue_sum_weekly_panel": total_rev_weekly,
        "revenue_sum_match_abs_tol": 1e-6,
        "revenue_sum_match": abs(total_rev_weekly - total_rev_tx) <= 1e-6,
    }

    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {out_meta}")

    print("\n[Summary]")
    print(f"Weekly panel shape: {weekly.shape} (weeks, columns)")
    print(f"week_start min: {meta['week_start_min']}")
    print(f"week_start max: {meta['week_start_max']}")
    print(f"Total revenue (weekly sum): {total_rev_weekly:,.2f}")
    if meta["revenue_sum_match"]:
        print("[OK] Revenue sum matches (within tolerance).")
    else:
        diff = total_rev_weekly - total_rev_tx
        print(f"[WARN] Revenue sum mismatch (weekly - tx) = {diff:,.6f}")
    if missing_weeks > 0:
        print(f"[WARN] Missing weeks detected: {missing_weeks} (non-continuous panel).")

    print("\n[OK] Step 02 completed.")


if __name__ == "__main__":
    main()
