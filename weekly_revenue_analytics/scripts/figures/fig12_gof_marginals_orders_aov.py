from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def find_project_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "data").exists() and (p / "scripts").exists():
            return p
        p = p.parent
    raise RuntimeError("Cannot find project root (expected data/ and scripts/ as siblings).")


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = find_project_root(THIS_FILE)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASETS_DIR = PROCESSED_DIR / "datasets"
AUDITS_DIR = PROCESSED_DIR / "audits"
FIG_DIR = PROJECT_ROOT / "figures"
AUDITS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

IN_PANEL_PARQUET = DATASETS_DIR / "weekly_panel.parquet"
IN_PANEL_CSV = DATASETS_DIR / "weekly_panel.csv"


def load_weekly_panel() -> pd.DataFrame:
    if IN_PANEL_PARQUET.exists():
        try:
            return pd.read_parquet(IN_PANEL_PARQUET)
        except Exception as e:
            print(f"[WARN] Failed to read parquet ({type(e).__name__}: {e}). Falling back to CSV.")
    if IN_PANEL_CSV.exists():
        df = pd.read_csv(IN_PANEL_CSV, encoding="utf-8-sig")
        df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
        return df
    raise FileNotFoundError("weekly_panel not found. Run ETL 02 first.")


@dataclass
class FitResult:
    name: str
    params: tuple
    n_params: int
    loglik: float
    aic: float
    bic: float
    ks_stat: float
    ks_p: float
    cvm_stat: float
    cvm_p: float


def _safe_logpdf_sum(dist, x: np.ndarray, params: tuple) -> float:
    lp = dist.logpdf(x, *params)
    lp = np.where(np.isfinite(lp), lp, -1e12)
    return float(lp.sum())


def fit_continuous_candidates(x: np.ndarray, candidates: list[tuple[str, object]]) -> list[FitResult]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        raise ValueError(f"Too few samples for GoF (n={n}).")

    out: list[FitResult] = []
    for name, dist in candidates:
        try:
            params = dist.fit(x)
            k = len(params)
            loglik = _safe_logpdf_sum(dist, x, params)

            aic = 2 * k - 2 * loglik
            bic = math.log(n) * k - 2 * loglik

            ks_stat, ks_p = stats.kstest(x, dist.cdf, args=params)
            cvm = stats.cramervonmises(x, dist.cdf, args=params)

            out.append(
                FitResult(
                    name=name,
                    params=tuple(params),
                    n_params=int(k),
                    loglik=float(loglik),
                    aic=float(aic),
                    bic=float(bic),
                    ks_stat=float(ks_stat),
                    ks_p=float(ks_p),
                    cvm_stat=float(cvm.statistic),
                    cvm_p=float(cvm.pvalue),
                )
            )
        except Exception as e:
            print(f"[WARN] Fit failed for {name}: {type(e).__name__}: {e}")
            continue

    out.sort(key=lambda r: r.aic)
    return out


def fit_count_candidates(x: np.ndarray) -> pd.DataFrame:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x = x[x >= 0]
    x_int = np.round(x).astype(int)
    n = len(x_int)
    if n < 20:
        raise ValueError(f"Too few samples for GoF (n={n}).")

    rows = []

    lam = float(np.mean(x_int))
    loglik = float(stats.poisson.logpmf(x_int, mu=lam).sum())
    k = 1
    aic = 2 * k - 2 * loglik
    bic = math.log(n) * k - 2 * loglik

    xs = np.sort(x_int)
    ecdf = np.arange(1, n + 1) / n
    cdf = stats.poisson.cdf(xs, mu=lam)
    ks_like = float(np.max(np.abs(ecdf - cdf)))

    rows.append(dict(model="Poisson", params={"lambda": lam}, n_params=k, loglik=loglik, AIC=aic, BIC=bic, KS_like=ks_like))

    mu = float(np.mean(x_int))
    var = float(np.var(x_int, ddof=1))
    if var > mu + 1e-9:
        r = mu * mu / (var - mu)
        p = r / (r + mu)
        loglik_nb = float(stats.nbinom.logpmf(x_int, n=r, p=p).sum())
        k = 2
        aic_nb = 2 * k - 2 * loglik_nb
        bic_nb = math.log(n) * k - 2 * loglik_nb
        cdf_nb = stats.nbinom.cdf(xs, n=r, p=p)
        ks_nb = float(np.max(np.abs(ecdf - cdf_nb)))
        rows.append(dict(model="NegBin(MoM)", params={"r": float(r), "p": float(p)}, n_params=k, loglik=loglik_nb, AIC=aic_nb, BIC=bic_nb, KS_like=ks_nb))
    else:
        rows.append(dict(model="NegBin(MoM)", params={"note": "var<=mean (MoM invalid)"}, n_params=2, loglik=np.nan, AIC=np.nan, BIC=np.nan, KS_like=np.nan))

    x_pos = x_int[x_int > 0]
    if len(x_pos) >= 20:
        s, loc, scale = stats.lognorm.fit(x_pos, floc=0)
        params = (s, loc, scale)
        loglik_ln = float(stats.lognorm.logpdf(x_pos, *params).sum())
        k = 2
        aic_ln = 2 * k - 2 * loglik_ln
        bic_ln = math.log(len(x_pos)) * k - 2 * loglik_ln

        xs2 = np.sort(x_pos)
        ecdf2 = np.arange(1, len(xs2) + 1) / len(xs2)
        cdf2 = stats.lognorm.cdf(xs2, *params)
        ks2 = float(np.max(np.abs(ecdf2 - cdf2)))

        rows.append(dict(model="Lognormal(floc=0)", params={"s": float(s), "scale": float(scale)}, n_params=k, loglik=loglik_ln, AIC=aic_ln, BIC=bic_ln, KS_like=ks2))

    return pd.DataFrame(rows).sort_values("AIC", na_position="last").reset_index(drop=True)


def main():
    df = load_weekly_panel()
    required = ["week_start", "orders", "aov"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"weekly_panel missing columns: {miss}")

    d = df.copy()
    d["orders"] = pd.to_numeric(d["orders"], errors="coerce")
    d["aov"] = pd.to_numeric(d["aov"], errors="coerce")
    d = d.dropna(subset=["orders", "aov"]).copy()

    orders = d["orders"].values.astype(float)
    aov = d["aov"].values.astype(float)
    aov = aov[aov > 0]

    name2dist = {"Gamma": stats.gamma, "Lognormal": stats.lognorm, "Weibull": stats.weibull_min}
    aov_candidates = [(k, v) for k, v in name2dist.items()]
    aov_fits = fit_continuous_candidates(aov, aov_candidates)
    orders_fit_df = fit_count_candidates(orders)

    out_aov_csv = AUDITS_DIR / "gof_aov_candidates.csv"
    pd.DataFrame([r.__dict__ for r in aov_fits]).to_csv(out_aov_csv, index=False, encoding="utf-8-sig")
    print(f"[Write] {out_aov_csv}")

    out_orders_csv = AUDITS_DIR / "gof_orders_candidates.csv"
    orders_fit_df.to_csv(out_orders_csv, index=False, encoding="utf-8-sig")
    print(f"[Write] {out_orders_csv}")

    if not aov_fits:
        raise RuntimeError("No successful AOV fits.")
    best = aov_fits[0]
    best_dist = name2dist[best.name]

    out_best = AUDITS_DIR / "gof_best_marginals.json"
    out_best.write_text(
        json.dumps(
            {
                "AOV_best": {
                    "name": best.name,
                    "params": [float(x) for x in best.params],
                    "AIC": best.aic,
                    "BIC": best.bic,
                    "KS_p": best.ks_p,
                    "CvM_p": best.cvm_p,
                },
                "Orders_table_path": str(out_orders_csv.name),
                "AOV_table_path": str(out_aov_csv.name),
                "note": "KS/CvM p-values are based on fitted parameters (optimistic). State this as an approximation in the report.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Write] {out_best}")

    # =========================
    # Fig.12 group: (a) ECDF vs fitted CDF, (b) QQ plot
    # =========================
    x = np.asarray(aov, dtype=float)
    x = x[np.isfinite(x)]
    xs = np.sort(x)
    n = len(xs)
    ecdf = np.arange(1, n + 1) / n
    cdf = best_dist.cdf(xs, *best.params)

    p = (np.arange(1, n + 1) - 0.5) / n
    q = best_dist.ppf(p, *best.params)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # (a)
    ax = axes[0]
    ax.plot(xs, ecdf, label="Empirical CDF")
    ax.plot(xs, cdf, label=f"Fitted CDF ({best.name})")
    ax.set_xlabel("x")
    ax.set_ylabel("CDF")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="best")
    ax.text(0.02, 0.98, "(a)", transform=ax.transAxes, va="top", ha="left")

    # (b)
    ax = axes[1]
    ax.scatter(q, xs, s=14)
    mn = float(np.nanmin([q.min(), xs.min()]))
    mx = float(np.nanmax([q.max(), xs.max()]))
    ax.plot([mn, mx], [mn, mx], linestyle="--", linewidth=1.0)
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Empirical quantiles")
    ax.set_title(f"QQ plot: {best.name}")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.text(0.02, 0.98, "(b)", transform=ax.transAxes, va="top", ha="left")

    fig.tight_layout()
    out_fig = FIG_DIR / "fig12_marginals_gof.png"
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"[Write] {out_fig}")

    print("\n[OK] Fig.12 marginal GoF group figure generated.")


if __name__ == "__main__":
    main()
