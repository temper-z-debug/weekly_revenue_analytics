from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time


def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "data").exists() and (p / "scripts").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root (expected data/ and scripts/ as siblings).")


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _versioned_name(dst: Path) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    return dst.with_name(f"{dst.stem}__{ts}{dst.suffix}")


def move_one(src: Path, dst_dir: Path, mode: str, dry_run: bool) -> None:
    if not src.exists():
        return

    ensure_dir(dst_dir)
    dst = dst_dir / src.name

    if dst.exists():
        if mode == "skip":
            print(f"[SKIP] {src} -> {dst} (exists)")
            return
        if mode == "overwrite":
            print(f"[OVERWRITE] removing existing {dst}")
            if not dry_run:
                dst.unlink()
        elif mode == "version":
            new_dst = _versioned_name(dst)
            print(f"[VERSION] {dst} exists, moving to {new_dst.name}")
            dst = new_dst
        else:
            raise ValueError(f"Unknown mode={mode}")

    print(f"[MOVE] {src} -> {dst}")
    if dry_run:
        return

    try:
        shutil.move(str(src), str(dst))
    except Exception as e:
        raise RuntimeError(f"Failed to move {src} -> {dst}: {e}") from e


def move_many(processed: Path, names: list[str], dst_dir: Path, mode: str, dry_run: bool) -> None:
    for name in names:
        move_one(processed / name, dst_dir, mode=mode, dry_run=dry_run)


def move_glob(processed: Path, pattern: str, dst_dir: Path, mode: str, dry_run: bool) -> None:
    for src in processed.glob(pattern):
        if src.is_file():
            move_one(src, dst_dir, mode=mode, dry_run=dry_run)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["skip", "overwrite", "version"], default="version",
                    help="If destination exists: skip, overwrite, or version (default: version).")
    ap.add_argument("--dry_run", action="store_true", help="Print actions without moving files.")
    args = ap.parse_args()

    root = find_project_root(Path(__file__))
    processed = root / "data" / "processed"
    if not processed.exists():
        raise FileNotFoundError(f"Missing: {processed}")

    datasets = processed / "datasets"
    audits = processed / "audits"
    outputs = processed / "outputs"
    params = processed / "params"
    sim = processed / "sim"
    legacy = processed / "legacy"

    for d in [datasets, audits, outputs, params, sim, legacy]:
        ensure_dir(d)

    # ---- datasets ----
    move_many(processed, [
        "clean_transactions.parquet",
        "weekly_panel.parquet",
        "weekly_panel.csv",
    ], datasets, mode=args.mode, dry_run=args.dry_run)

    # ---- audits ----
    move_many(processed, [
        "quick_check_report.json",
        "etl_row_audit.csv",
        "clean_schema.json",
        "weekly_panel_metadata.json",
        "data_quality_audit.csv",
    ], audits, mode=args.mode, dry_run=args.dry_run)

    # ---- outputs ----
    move_many(processed, [
        "fig07_lr_baseline_predictions.csv",
        "fig07_lr_baseline_metrics.json",
        "fig08_predictions.csv",
        "fig08_metrics.json",
        "fig08_season_predictions.csv",
        "fig08_season_metrics.json",
        "peak_weeks_test.csv",
        "peak_weeks_test.json",
        "model_metrics_weekly.csv",
        "model_metrics_weekly_with_drivers.csv",
        "model_metrics_weekly_with_drivers_plus_season.csv",
    ], outputs, mode=args.mode, dry_run=args.dry_run)

    # also pick up any fig0X/fig1X outputs that may not be listed explicitly
    move_glob(processed, "fig0*.csv", outputs, mode=args.mode, dry_run=args.dry_run)
    move_glob(processed, "fig0*.json", outputs, mode=args.mode, dry_run=args.dry_run)

    # ---- params ----
    move_many(processed, [
        "fig09_uq_params.json",
        "uq_params_fig09.csv",
    ], params, mode=args.mode, dry_run=args.dry_run)

    # ---- sim ----
    move_many(processed, [
        "copula_risk_ci_fig11.csv",
        "fig11_risk_vs_rho_ci.csv",
        "fig11_risk_vs_rho_ci.json",
    ], sim, mode=args.mode, dry_run=args.dry_run)

    # common simulation caches/artifacts (yours include gamma ref)
    move_glob(processed, "fig10*.csv", sim, mode=args.mode, dry_run=args.dry_run)
    move_glob(processed, "fig10*.json", sim, mode=args.mode, dry_run=args.dry_run)
    move_glob(processed, "fig11_gamma_ref.*", sim, mode=args.mode, dry_run=args.dry_run)
    move_glob(processed, "*.npz", sim, mode=args.mode, dry_run=args.dry_run)
    move_glob(processed, "*.npy", sim, mode=args.mode, dry_run=args.dry_run)

    # ---- legacy ----
    move_many(processed, [
        "clean_sales.parquet",
        "weekly_predictions.csv",
        "weekly_predictions_with_drivers.csv",
        "weekly_predictions_with_drivers_plus_season.csv",
        "robust_bounds_weekly.csv",
    ], legacy, mode=args.mode, dry_run=args.dry_run)

    print("\n[OK] cleanup_processed completed.")
    print("New layout:")
    print(f"  - {datasets.relative_to(root)}")
    print(f"  - {audits.relative_to(root)}")
    print(f"  - {outputs.relative_to(root)}")
    print(f"  - {params.relative_to(root)}")
    print(f"  - {sim.relative_to(root)}")
    print(f"  - {legacy.relative_to(root)}")


if __name__ == "__main__":
    main()
