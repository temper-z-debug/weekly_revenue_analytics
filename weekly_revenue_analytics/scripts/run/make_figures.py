from __future__ import annotations

import argparse
import time
import traceback
from typing import Callable, List, Tuple


def _import_fig_mains() -> List[Tuple[str, Callable[[], None]]]:
    """
    Import figure modules lazily and return (name, main_func) list.
    This avoids import-time failures blocking all figures at once.
    """
    figs: List[Tuple[str, Callable[[], None]]] = []

    from scripts.figures import fig01_weekly_revenue_ma4
    figs.append(("fig01_weekly_revenue_ma4", fig01_weekly_revenue_ma4.main))

    from scripts.figures import fig02_weekly_aov_ma4
    figs.append(("fig02_weekly_aov_ma4", fig02_weekly_aov_ma4.main))

    from scripts.figures import fig03_orders_vs_customers
    figs.append(("fig03_orders_vs_customers", fig03_orders_vs_customers.main))

    from scripts.figures import fig04_revenue_hist_p01_p99
    figs.append(("fig04_revenue_hist_p01_p99", fig04_revenue_hist_p01_p99.main))

    from scripts.figures import fig05_extreme_weeks_timeseries
    figs.append(("fig05_extreme_weeks_timeseries", fig05_extreme_weeks_timeseries.main))

    from scripts.figures import fig06_yoy_growth_52w
    figs.append(("fig06_yoy_growth_52w", fig06_yoy_growth_52w.main))

    from scripts.figures import fig07_holdout_lr_baseline
    figs.append(("fig07_holdout_lr_baseline", fig07_holdout_lr_baseline.main))

    from scripts.figures import fig08_holdout_predictions_lr_rf
    figs.append(("fig08_holdout_predictions_lr_rf", fig08_holdout_predictions_lr_rf.main))

    from scripts.figures import fig09_monte_carlo_uq
    figs.append(("fig09_monte_carlo_uq", fig09_monte_carlo_uq.main))

    from scripts.figures import fig10_copula_rho_sweep_cdf
    figs.append(("fig10_copula_rho_sweep_cdf", fig10_copula_rho_sweep_cdf.main))

    from scripts.figures import fig11_risk_vs_rho_ci
    figs.append(("fig11_risk_vs_rho_ci", fig11_risk_vs_rho_ci.main))

    return figs


def main() -> None:
    ap = argparse.ArgumentParser(description="Run all figure scripts (A-scheme: python -m).")
    ap.add_argument(
        "--stop_on_fail",
        action="store_true",
        help="Stop immediately on the first failure (default: continue and summarize).",
    )
    ap.add_argument(
        "--only",
        type=str,
        default="",
        help="Run only figures whose module name contains this substring (case-insensitive).",
    )
    args = ap.parse_args()

    figs = _import_fig_mains()

    if args.only.strip():
        key = args.only.strip().lower()
        figs = [(n, f) for (n, f) in figs if key in n.lower()]

    if not figs:
        raise SystemExit("No figures selected to run.")

    failed = []
    t0_all = time.time()

    print("=" * 100)
    print("RUN: make_figures (module mode)")
    print("Usage: python -m scripts.run.make_figures")
    print("=" * 100)

    for name, fn in figs:
        print("\n" + "=" * 100)
        print(f"[RUN ] {name}")
        print("=" * 100)
        t0 = time.time()
        try:
            fn()
            dt = time.time() - t0
            print(f"[DONE] {name}  ({dt:.2f}s)")
        except Exception as e:
            dt = time.time() - t0
            print(f"[FAIL] {name}  ({dt:.2f}s)  error={e!r}")
            traceback.print_exc()
            failed.append(name)
            if args.stop_on_fail:
                break

    dt_all = time.time() - t0_all
    print("\n" + "=" * 100)
    print(f"[SUMMARY] Total time: {dt_all:.2f}s")
    if failed:
        print("[SUMMARY] Failed figures:")
        for n in failed:
            print(f"  - {n}")
        raise SystemExit(1)
    else:
        print("[SUMMARY] All figures completed successfully.")
        print("=" * 100)


if __name__ == "__main__":
    main()
