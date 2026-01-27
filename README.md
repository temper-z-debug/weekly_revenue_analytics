# Weekly Revenue Tail Risk Analytics

This repository presents a reproducible, script-driven workflow for quantifying **weekly revenue tail risk** under **structural modelling uncertainty**.  
It is built as a portfolio project with a focus on: (i) explicit assumptions, (ii) dependence-aware uncertainty quantification, and (iii) artifacts that can be regenerated end-to-end.

The analysis is organized around the decomposition **Revenue = Orders × AOV** and separates **marginal modelling** from **dependence modelling** (copula construction), so model misspecification is treated as a first-class uncertainty source.

---

## What you can review quickly

- **Preview figures (committed):** `figures/` (Fig01–Fig17)
- **Core scripts:** `scripts/` (ETL → weekly panel → figures → diagnostics)
- **DB + schema:** `db/retail.sqlite`, `db/schema.sql`
- **Processed artifacts:** `data/processed/` (datasets, audits, params, sim)

---

## Project questions

1) How does weekly revenue evolve over time, and what constitutes an “extreme week”?  
2) Are tail outcomes driven by **Orders** or **AOV** (via `Revenue = Orders × AOV`)?  
3) How sensitive are tail metrics (VaR/CVaR) to **marginal family choice**?  
4) How sensitive are tail metrics to the **dependence mechanism** (Gaussian copula vs t-copula)?  
5) How robust are tail conclusions when accounting for short-range dependence (**Moving Block Bootstrap**, MBB)?

---

## Methodology overview

- **Exploratory structure + extremes (context)**  
  Weekly smoothing (MA4), quantile-based extremes (p01/p99), and 52-week YoY alignment.

- **Predictive evaluation (context; time-consistent)**  
  Chronological holdout and rolling-origin CV; interpretable LR baseline vs LR/RF with drivers.

- **Stochastic simulation (parametric UQ)**  
  Monte Carlo propagation through `Revenue = Orders × AOV` to estimate VaR/CVaR under fitted marginals.

- **Dependence modelling (copulas)**  
  Keep marginals fixed and vary dependence strength (`rho` grid) and dependence family (Gaussian copula vs t-copula).

- **Dependence-aware robustness (MBB)**  
  Moving Block Bootstrap provides a tail-risk distribution and uncertainty intervals under time dependence.

---

## Key findings (selected)

> The dataset span is limited (2010–2011). The emphasis is on **assumption-conditional inference**, **robustness**, and **transparent uncertainty quantification**.

1) **Tail risk is structurally sensitive to modelling assumptions** (marginals + dependence).  
2) **Orders are strongly over-dispersed**, motivating count-coherent models (e.g., NegBin) and family-level sensitivity checks (see Fig12, Fig16).  
3) **Copula mechanism matters beyond dependence strength** under identical `rho` grids (see Fig17).  
4) **Time dependence can widen tail-risk uncertainty**, assessed via MBB and block-length sensitivity (see Fig15, diagnostics `22_*`).

### Quantified highlights (fill from generated outputs)

After running the pipeline, you can populate this with the exact numbers exported under `data/processed/outputs/`:

| Highlight | Where it comes from |
|---|---|
| VaR (0.99) range across marginal families: **[min]–[max]** (delta **[xx]%**) | Fig16 + exported risk summary |
| CVaR (0.99) shift from Gaussian copula to t-copula at matched `rho`: **[xx]%** | Fig17 + exported risk summary |
| MBB CI width inflation vs i.i.d. bootstrap: **[xx]%** | Fig15 + exported bootstrap summary |

---

## Repository structure

```text
weekly_revenue_analytics/
├── data/
│   ├── processed/
│   │   ├── add/
│   │   ├── audits/
│   │   ├── datasets/
│   │   ├── legacy/
│   │   ├── outputs/
│   │   ├── params/
│   │   └── sim/
│   │       └── monthly_revenue.csv
│   └── README.md
├── db/
│   ├── retail.sqlite
│   └── schema.sql
├── figures/
│   ├── fig01.png
│   ├── ...
│   └── fig17.png
├── scripts/
│   ├── diagnostics/
│   │   ├── 21_tcopula_nu_sweep.py
│   │   ├── 22_mbb_blocklen_sensitivity.py
│   │   ├── 23_mc_convergence_ngrid.py
│   │   └── fasfa.py
│   ├── etl/
│   │   ├── 00_quick_check.py
│   │   ├── 01_clean_transactions.py
│   │   ├── 02_build_weekly_panel.py
│   │   └── __init__.py
│   ├── figures/
│   │   ├── fig01_weekly_revenue_ma4.py
│   │   ├── fig02_weekly_aov_ma4.py
│   │   ├── fig03_orders_vs_customers.py
│   │   ├── fig04_revenue_hist_p01_p99.py
│   │   ├── fig05_extreme_weeks_timeseries.py
│   │   ├── fig06_yoy_growth_52w.py
│   │   ├── fig07_holdout_lr_baseline.py
│   │   ├── fig08_holdout_predictions_lr_rf.py
│   │   ├── fig09_monte_carlo_uq.py
│   │   ├── fig10_copula_rho_sweep_cdf.py
│   │   ├── fig11_risk_vs_rho_ci.py
│   │   ├── fig12_gof_marginals_orders_aov.py
│   │   ├── fig13_residual_diagnostics_lr.py
│   │   ├── fig14_rolling_origin_cv.py
│   │   ├── fig15_block_bootstrap_uq.py
│   │   ├── fig16_marginal_family_sensitivity.py
│   │   └── fig17_copula_family_sensitivity.py
│   ├── legacy/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── ablation_fit_lr_rf_drivers_no_season.py
│   │   └── fig08_fit_lr_rf_drivers_plus_season.py
│   ├── run/
│   │   ├── __init__.py
│   │   ├── cleanup_processed.py
│   │   └── make_figures.py
│   └── utils/
│       ├── __init__.py
│       ├── common.py
│       └── sim_utils.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Data source

This project is based on the **Online Retail II** transactional dataset (UCI Machine Learning Repository):

- Chen, D. (2015). *Online Retail II Data Set*. UCI Machine Learning Repository.  
  <https://archive.ics.uci.edu/dataset/352/online+retail>

If the raw transaction CSV is not included in this repository (licensing / size), the pipeline expects it to be provided locally and will produce the cleaned and aggregated weekly artifacts under `data/processed/`.

---

## Data preprocessing (brief)

Preprocessing and aggregation rules are implemented in:

- `scripts/etl/01_clean_transactions.py` (transaction-level cleaning)
- `scripts/etl/02_build_weekly_panel.py` (weekly aggregation to build `weekly_panel`)

To keep the README lightweight while remaining auditable, cleaning outcomes are summarized as **generated audit artifacts** under:

- `data/processed/audits/` (row-drop summaries, validation checks, and reconciliation logs)

If you are reviewing quickly: check `audits/` to see what was removed and why, then verify the final weekly dataset in `datasets/weekly_panel.*`.

---

## Reproducible runs

### Install dependencies

From the repository root:

```bash
pip install -r requirements.txt
```

### Build the weekly panel (ETL)

```bash
python scripts/etl/00_quick_check.py
python scripts/etl/01_clean_transactions.py
python scripts/etl/02_build_weekly_panel.py
```

Expected outputs (paths may vary by script settings):

- `data/processed/datasets/weekly_panel.parquet` (or `.csv`)
- `data/processed/audits/` (validation logs / summaries)

### Generate all figures (recommended)

```bash
python scripts/run/make_figures.py
```

Figures will be written to:

- `figures/` (or `data/processed/outputs/` depending on configuration)

### Run a single figure script (example)

```bash
python scripts/figures/fig10_copula_rho_sweep_cdf.py
```

---

## Diagnostics / robustness checks

```bash
python scripts/diagnostics/23_mc_convergence_ngrid.py
python scripts/diagnostics/22_mbb_blocklen_sensitivity.py
python scripts/diagnostics/21_tcopula_nu_sweep.py
```

Default settings (where applicable; see the scripts for the exact parameters and how to override):

- **Moving Block Bootstrap (MBB):** `block_len = 8` (weeks), `n_boot = 2000`, `alpha = 0.05`  
  Block-length sensitivity is evaluated in `22_mbb_blocklen_sensitivity.py`.
- **Monte Carlo convergence:** grid / sample sizes are stress-tested in `23_mc_convergence_ngrid.py`.
- **t-copula degrees of freedom:** `nu` is swept in `21_tcopula_nu_sweep.py` to assess tail dependence sensitivity.

---

## Outputs and artifacts

Generated artifacts typically land under:

- `data/processed/outputs/`
- `data/processed/params/`
- `data/processed/sim/`
- `data/processed/audits/`

Recommended version control practice:

- **Commit:** `figures/` (preview figures), core scripts, `README.md`
- **Do not commit (optional):** large runtime artifacts under `data/processed/outputs/` (unless you want fully cached results)

---

## Notes on naming

- The repository is **weekly_revenue_analytics**.
- A legacy artifact may still be named `monthly_revenue.csv` under `data/processed/sim/`. If you keep it, add a short note in `data/processed/sim/README.md` to avoid confusion (weekly repo, legacy monthly filename).

---

## References (selected)

- Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges. *Publications de l’Institut de Statistique de l’Université de Paris*.  
- McNeil, A. J., Frey, R., & Embrechts, P. (2015). *Quantitative Risk Management: Concepts, Techniques and Tools* (Revised ed.). Princeton University Press.  
- Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21–41.  
- Lahiri, S. N. (2003). *Resampling Methods for Dependent Data*. Springer.

---

## Author

**Zhong Yuyang**  
Email: `zhongyuyangm4@gmail.com`  
GitHub: <https://github.com/temper-z-debug/weekly_revenue_analytics>

---

## License

MIT License
