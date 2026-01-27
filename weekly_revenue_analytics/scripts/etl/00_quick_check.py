from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.utils.common import init_paths


REQUIRED_COLS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

RENAME_MAP = {
    "invoice": "InvoiceNo",
    "invoiceno": "InvoiceNo",
    "invoice no": "InvoiceNo",
    "invoiceno.": "InvoiceNo",
    "invoice number": "InvoiceNo",
    "stockcode": "StockCode",
    "stock code": "StockCode",
    "description": "Description",
    "quantity": "Quantity",
    "qty": "Quantity",
    "invoicedate": "InvoiceDate",
    "invoice date": "InvoiceDate",
    "date": "InvoiceDate",
    "price": "UnitPrice",
    "unitprice": "UnitPrice",
    "unit price": "UnitPrice",
    "customerid": "CustomerID",
    "customer id": "CustomerID",
    "customer id.": "CustomerID",
    "customer": "CustomerID",
    "country": "Country",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols_raw = list(df.columns)
    cols_norm = []
    for c in cols_raw:
        key = str(c).strip().lower().replace("\ufeff", "")
        key = " ".join(key.split())
        cols_norm.append(RENAME_MAP.get(key, c))
    out = df.copy()
    out.columns = cols_norm
    return out


def resolve_raw_file(project_root: Path, raw_path: str | None, default_name: str) -> Path:
    default = project_root / "data" / "raw" / default_name

    if raw_path and raw_path.strip():
        p = Path(raw_path.strip())
        if not p.is_absolute():
            # allow relative path w.r.t. project root for convenience
            p = (project_root / p).resolve()
        if p.exists():
            return p

    if default.exists():
        return default

    raise FileNotFoundError(
        "Raw CSV not found. Expected:\n"
        f"- {default}\n"
        'Fix: put the file at data/raw/<name>.csv, or run with --raw_path "<path>".'
    )


def build_report(df_norm: pd.DataFrame) -> dict:
    out: dict = {
        "shape": list(df_norm.shape),
        "columns": list(df_norm.columns),
    }

    missing_required = [c for c in REQUIRED_COLS if c not in df_norm.columns]
    out["missing_required_cols"] = missing_required
    if missing_required:
        return out

    miss_rates = {c: float(df_norm[c].isna().mean()) for c in REQUIRED_COLS}
    out["missing_rates"] = miss_rates

    dates = pd.to_datetime(df_norm["InvoiceDate"], errors="coerce")
    out["date_min"] = str(dates.min())
    out["date_max"] = str(dates.max())
    out["bad_date_share"] = float(dates.isna().mean())

    inv = df_norm["InvoiceNo"].astype(str)
    qty = pd.to_numeric(df_norm["Quantity"], errors="coerce")
    price = pd.to_numeric(df_norm["UnitPrice"], errors="coerce")

    out["cancel_share"] = float(inv.str.startswith("C").mean())
    out["qty_leq_0_share"] = float((qty.fillna(1) <= 0).mean())  # NaN treated as non-issue
    out["price_leq_0_share"] = float((price.fillna(1) <= 0).mean())
    out["duplicated_row_share"] = float(df_norm.duplicated().mean())

    mask_sales = ~inv.str.startswith("C")
    out["total_revenue_sum_non_cancel_raw_level"] = float((qty[mask_sales] * price[mask_sales]).sum(skipna=True))

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_path", type=str, default="", help="Path to raw CSV (absolute or relative to project root).")
    ap.add_argument("--default_name", type=str, default="online_retail_II.csv", help="Default raw file name under data/raw/")
    args = ap.parse_args()

    P = init_paths(Path(__file__).resolve())
    raw_file = resolve_raw_file(P.root, args.raw_path, args.default_name)

    out_json = P.audits / "quick_check_report.json"

    print("=" * 80)
    print("Quick Check: Online Retail II Raw Transactions")
    print(f"Raw file: {raw_file}")
    print(f"Output:   {out_json}")
    print("=" * 80)

    # read only needed columns to save memory
    df = pd.read_csv(raw_file, encoding="utf-8-sig", usecols=lambda c: str(c).strip() != "")
    df_norm = normalize_columns(df)

    # If raw columns are messy, after normalization we can keep only required columns + extra for reporting
    report = build_report(df_norm)

    if report.get("missing_required_cols"):
        print("[ERROR] Missing required columns after normalization:")
        for c in report["missing_required_cols"]:
            print(f"  - {c}")
    else:
        mr = report["missing_rates"]
        print("[Missing rates] CustomerID={:.4f}% | Description={:.4f}%".format(mr["CustomerID"] * 100, mr["Description"] * 100))
        print("[Dates] {}  ->  {}".format(report["date_min"], report["date_max"]))
        print("[Quality] cancel={:.4f}% | qty<=0={:.4f}% | price<=0={:.4f}% | dup={:.4f}%".format(
            report["cancel_share"] * 100,
            report["qty_leq_0_share"] * 100,
            report["price_leq_0_share"] * 100,
            report["duplicated_row_share"] * 100,
        ))
        print("[Sanity] revenue_sum(non-cancel, raw-level) = {:,.2f}".format(report["total_revenue_sum_non_cancel_raw_level"]))
        print("[OK] Quick check completed.")

    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {out_json}")


if __name__ == "__main__":
    main()
