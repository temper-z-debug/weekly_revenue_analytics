# scripts/utils/common.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "data").exists() and (p / "scripts").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root (expected data/ and scripts/ as siblings).")


@dataclass(frozen=True)
class Paths:
    root: Path
    processed: Path
    audits: Path
    datasets: Path
    outputs: Path
    params: Path
    sim: Path
    legacy: Path
    figures: Path
    weekly_panel_parquet: Path
    weekly_panel_csv: Path


def init_paths(this_file: Path) -> Paths:
    root = find_project_root(this_file)

    processed = root / "data" / "processed"
    audits = processed / "audits"
    datasets = processed / "datasets"
    outputs = processed / "outputs"
    params = processed / "params"
    sim = processed / "sim"
    legacy = processed / "legacy"
    figures = root / "figures"

    for d in (audits, datasets, outputs, params, sim, legacy, figures):
        d.mkdir(parents=True, exist_ok=True)

    return Paths(
        root=root,
        processed=processed,
        audits=audits,
        datasets=datasets,
        outputs=outputs,
        params=params,
        sim=sim,
        legacy=legacy,
        figures=figures,
        weekly_panel_parquet=datasets / "weekly_panel.parquet",
        weekly_panel_csv=datasets / "weekly_panel.csv",
    )


def load_weekly_panel(P: Paths) -> pd.DataFrame:
    if P.weekly_panel_parquet.exists():
        df = pd.read_parquet(P.weekly_panel_parquet)
    elif P.weekly_panel_csv.exists():
        df = pd.read_csv(P.weekly_panel_csv, encoding="utf-8-sig")
    else:
        raise FileNotFoundError(
            "weekly_panel not found. Expected:\n"
            f"  - {P.weekly_panel_parquet}\n"
            f"  - {P.weekly_panel_csv}\n"
        )

    if "week_start" in df.columns:
        df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")

    return df


def require_columns(df: pd.DataFrame, cols: Iterable[str], name: str = "weekly_panel") -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def coerce_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def clean_time_series(df: pd.DataFrame, ycols: Iterable[str]) -> pd.DataFrame:
    cols = ["week_start", *list(ycols)]
    out = df.dropna(subset=cols).copy()
    out = out.sort_values("week_start")
    return out


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
