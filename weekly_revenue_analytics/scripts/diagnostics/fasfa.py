import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

ROOT = Path(r"C:\Users\zhong'c'x'j'x\Desktop\weekly_revenue_analytics")
PANEL_PATH = ROOT / "data" / "processed" /"datasets"/ "weekly_panel.parquet"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR /"add"/ "marginal_model_compare_aic_bic.csv"

ALPHA = 0.05

def fit_lognormal(x):
    # scipy lognorm parameterization: shape=s, loc, scale
    # constrain loc=0 for positive-support model
    s, loc, scale = stats.lognorm.fit(x, floc=0)
    ll = np.sum(stats.lognorm.logpdf(x, s, loc=loc, scale=scale))
    k = 2  # s, scale (loc fixed)
    return {"family": "Lognormal(floc=0)", "params": {"s": s, "loc": loc, "scale": scale}, "logL": ll, "k": k}

def fit_gamma(x):
    a, loc, scale = stats.gamma.fit(x, floc=0)
    ll = np.sum(stats.gamma.logpdf(x, a, loc=loc, scale=scale))
    k = 2  # a, scale (loc fixed)
    return {"family": "Gamma(floc=0)", "params": {"a": a, "loc": loc, "scale": scale}, "logL": ll, "k": k}

def fit_truncnorm_at0(x):
    # Fit mean/std of underlying normal by MLE on truncated normal at 0
    # scipy truncnorm uses a,b in standard units: (a=(0-mu)/sigma, b=inf)
    x = np.asarray(x, dtype=float)
    x = x[x >= 0]
    # initialize
    mu0 = np.mean(x)
    sd0 = np.std(x, ddof=1) if np.std(x, ddof=1) > 1e-9 else 1.0

    # optimize mu, log_sigma (simple coarse grid + local refine to avoid heavy dependencies)
    # This is robust enough for reporting AIC/BIC vs NegBin.
    mus = np.linspace(mu0 * 0.5, mu0 * 1.5, 41)
    sds = np.linspace(sd0 * 0.5, sd0 * 2.0, 41)

    best = (-np.inf, None, None)
    for mu in mus:
        for sd in sds:
            if sd <= 0:
                continue
            a = (0 - mu) / sd
            ll = np.sum(stats.truncnorm.logpdf(x, a=a, b=np.inf, loc=mu, scale=sd))
            if ll > best[0]:
                best = (ll, mu, sd)

    ll, mu_hat, sd_hat = best
    k = 2
    return {"family": "TruncNorm@0", "params": {"mu": float(mu_hat), "sigma": float(sd_hat)}, "logL": float(ll), "k": k}

def fit_negbin_mom(x):
    # NegBin2 via moments: Var = mu + mu^2/r  => r = mu^2/(Var-mu)
    x = np.asarray(x, dtype=float)
    mu = x.mean()
    var = x.var(ddof=1)
    if var <= mu + 1e-9:
        # near-Poisson; set r large
        r = 1e6
    else:
        r = mu**2 / (var - mu)

    # scipy nbinom uses parameters: n=r, p = r/(r+mu) such that mean = r*(1-p)/p = mu
    p = r / (r + mu)
    ll = np.sum(stats.nbinom.logpmf(x.astype(int), n=r, p=p))
    k = 2  # r, p (mu derived; still 2-parameter)
    return {"family": "NegBin(MoM)", "params": {"r": float(r), "p": float(p), "mu": float(mu), "var": float(var)}, "logL": float(ll), "k": k}

def aic_bic(logL, k, n):
    aic = 2*k - 2*logL
    bic = np.log(n)*k - 2*logL
    return aic, bic

def main():
    df = pd.read_parquet(PANEL_PATH)

    # adjust column names if needed
    # expected: orders, aov
    orders = df["orders"].astype(int).values
    aov = df["aov"].astype(float).values
    aov = aov[np.isfinite(aov)]
    aov = aov[aov > 0]

    results = []

    # Orders: TruncNorm vs NegBin
    fit1 = fit_truncnorm_at0(orders)
    aic1, bic1 = aic_bic(fit1["logL"], fit1["k"], len(orders))
    results.append({"variable": "orders", **fit1, "AIC": aic1, "BIC": bic1})

    fit2 = fit_negbin_mom(orders)
    aic2, bic2 = aic_bic(fit2["logL"], fit2["k"], len(orders))
    results.append({"variable": "orders", **fit2, "AIC": aic2, "BIC": bic2})

    # AOV: Lognormal vs Gamma
    fit3 = fit_lognormal(aov)
    aic3, bic3 = aic_bic(fit3["logL"], fit3["k"], len(aov))
    results.append({"variable": "aov", **fit3, "AIC": aic3, "BIC": bic3})

    fit4 = fit_gamma(aov)
    aic4, bic4 = aic_bic(fit4["logL"], fit4["k"], len(aov))
    results.append({"variable": "aov", **fit4, "AIC": aic4, "BIC": bic4})

    out = pd.DataFrame(results)
    out["params"] = out["params"].apply(lambda d: str(d))
    out.to_csv(OUT_CSV, index=False)

    print("\n=== Marginal model compare (AIC/BIC) ===")
    print(out[["variable", "family", "logL", "AIC", "BIC", "params"]].to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")

if __name__ == "__main__":
    main()
