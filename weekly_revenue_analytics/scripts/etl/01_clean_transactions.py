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
    cols_norm = []
    for c in df.columns:
        key = str(c).strip().lower().replace("\ufeff", "")
        key = " ".join(key.split())
        cols_norm.append(RENAME_MAP.get(key, c))
    out = df.copy()
    out.columns = cols_norm
    return out


def resolve_raw_file(project_root: Path, raw_path: str | None) -> Path:
    default = project_root / "data" / "raw" / "online_retail_II.csv"
    if raw_path and raw_path.strip():
        p = Path(raw_path.strip())
        if not p.is_absolute():
            p = (project_root / p).resolve()
        if p.exists():
            return p
    if default.exists():
        return default
    raise FileNotFoundError(
        "Raw CSV not found. Expected:\n"
        f"- {default}\n"
        'Fix: put the file at data/raw/online_retail_II.csv, or run with --raw_path "<path>".'
    )


def audit_step(audits: list[dict], step: str, before: int, after: int, note: str = "") -> None:
    removed = before - after
    audits.append(
        {
            "step": step,
            "rows_before": int(before),
            "rows_after": int(after),
            "removed": int(removed),
            "removed_share": float(removed / before) if before else 0.0,
            "note": note,
        }
    )


def build_schema_report(df: pd.DataFrame) -> dict:
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": [
            {"name": c, "dtype": str(df[c].dtype), "missing_rate": float(df[c].isna().mean())}
            for c in df.columns
        ],
    }


def build_quality_report(df_raw_norm: pd.DataFrame) -> dict:
    inv = df_raw_norm["InvoiceNo"].astype(str)
    qty = pd.to_numeric(df_raw_norm["Quantity"], errors="coerce")
    price = pd.to_numeric(df_raw_norm["UnitPrice"], errors="coerce")

    return {
        "shape": [int(df_raw_norm.shape[0]), int(df_raw_norm.shape[1])],
        "cancel_share": float(inv.str.startswith("C").mean()),
        "qty_leq_0_share": float((qty <= 0).mean()),
        "price_leq_0_share": float((price <= 0).mean()),
        "duplicated_row_share": float(df_raw_norm.duplicated().mean()),
        "customerid_missing_rate": float(df_raw_norm["CustomerID"].isna().mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_path", type=str, default="", help="Path to raw CSV (absolute or relative to project root).")
    args = ap.parse_args()

    P = init_paths(Path(__file__).resolve())
    raw_file = resolve_raw_file(P.root, args.raw_path)

    out_clean = P.datasets / "clean_transactions.parquet"
    out_audit = P.audits / "etl_row_audit.csv"
    out_schema = P.audits / "clean_schema.json"
    out_quality = P.audits / "data_quality_audit.csv"

    print("=" * 80)
    print("ETL Step 01: Clean Transactions")
    print(f"Raw file:       {raw_file}")
    print(f"Output dataset: {out_clean}")
    print(f"Output audits:  {P.audits}")
    print("=" * 80)

    # Read raw CSV (full read), but immediately normalize + select required columns
    df_raw = pd.read_csv(raw_file, encoding="utf-8-sig")
    df = normalize_columns(df_raw)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after normalization: {missing}")

    # keep only required cols to reduce memory footprint in downstream steps
    df = df[REQUIRED_COLS].copy()

    audits: list[dict] = []
    audit_step(audits, "raw_loaded", before=len(df), after=len(df), note="Online Retail II raw transactions (normalized)")

    # 1) drop exact duplicates
    before = len(df)
    df = df.drop_duplicates().copy()
    audit_step(audits, "drop_exact_duplicates", before=before, after=len(df), note="Exact row-level duplicates removed")

    # 2) remove cancellations
    before = len(df)
    inv = df["InvoiceNo"].astype(str)
    df = df.loc[~inv.str.startswith("C")].copy()
    audit_step(audits, "remove_cancellations", before=before, after=len(df), note="InvoiceNo starting with 'C' removed")

    # 3) keep valid sales: Quantity>0 and UnitPrice>0
    before = len(df)
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df = df.loc[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    audit_step(audits, "keep_valid_sales", before=before, after=len(df), note="Quantity>0 and UnitPrice>0")

    # 4) parse datetime and drop bad dates
    before = len(df)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.loc[df["InvoiceDate"].notna()].copy()
    audit_step(audits, "drop_bad_dates", before=before, after=len(df), note="Drop rows with invalid InvoiceDate parsing")

    # Write cleaned dataset
    df.to_parquet(out_clean, index=False)
    print(f"[Write] {out_clean}")

    # Write row audit
    pd.DataFrame(audits).to_csv(out_audit, index=False, encoding="utf-8-sig")
    print(f"[Write] {out_audit}")

    # Write schema
    out_schema.write_text(json.dumps(build_schema_report(df), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Write] {out_schema}")

    # Quality report (based on raw-normalized subset of required cols BEFORE filtering)
    quality = build_quality_report(normalize_columns(df_raw)[REQUIRED_COLS])
    pd.DataFrame([quality]).to_csv(out_quality, index=False, encoding="utf-8-sig")
    print(f"[Write] {out_quality}")

    # Summary
    cust_miss = float(df["CustomerID"].isna().mean())
    total_rev = float((df["Quantity"] * df["UnitPrice"]).sum(skipna=True))

    print("\n[Summary]")
    print(f"Clean transactions shape: {df.shape}")
    print(f"CustomerID missing rate (retained): {cust_miss*100:.4f}%  (kept for revenue; impacts active_customers only)")
    print(f"Total revenue (cleaned): {total_rev:,.2f}")
    print("\n[OK] Step 01 completed.")


if __name__ == "__main__":
    main()
