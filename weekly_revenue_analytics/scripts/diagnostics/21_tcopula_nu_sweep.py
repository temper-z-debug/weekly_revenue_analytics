import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

ROOT = Path(r"C:\Users\zhong'c'x'j'x\Desktop\weekly_revenue_analytics")
PANEL_PATH = ROOT / "data" / "processed" /"datasets"/"weekly_panel.parquet"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR /"add"/ "tcopula_nu_sweep_var_cvar.csv"

ALPHA = 0.05
N_MC = 50000

NU_LIST = [4, 8, 20]
RHO_GRID = [-0.3, -0.1, 0.0, 0.1, 0.3]  # 你可以换成你 fig10/11 用的同一网格

def var_cvar(samples, alpha=0.05):
    q = np.quantile(samples, alpha)
    cvar = samples[samples <= q].mean()
    return float(q), float(cvar)

def fit_orders_negbin_mom(x):
    x = np.asarray(x, dtype=float)
    mu = x.mean()
    var = x.var(ddof=1)
    if var <= mu + 1e-9:
        r = 1e6
    else:
        r = mu**2 / (var - mu)
    p = r / (r + mu)
    return r, p

def fit_aov_lognormal(x):
    s, loc, scale = stats.lognorm.fit(x, floc=0)
    return s, scale  # loc fixed

def sample_marginals(n, orders_r, orders_p, aov_s, aov_scale, u_o, u_a):
    # inverse CDF mapping
    o = stats.nbinom.ppf(u_o, n=orders_r, p=orders_p).astype(float)
    a = stats.lognorm.ppf(u_a, s=aov_s, loc=0, scale=aov_scale).astype(float)
    return o, a

def tcopula_uv(n, rho, nu, seed=42):
    rng = np.random.default_rng(seed)
    # generate bivariate t with correlation rho
    cov = np.array([[1.0, rho], [rho, 1.0]])
    z = rng.multivariate_normal(mean=[0,0], cov=cov, size=n)
    w = rng.chisquare(df=nu, size=n) / nu
    t = z / np.sqrt(w)[:, None]  # bivariate t
    u = stats.t.cdf(t, df=nu)    # transform to uniforms
    return u[:,0], u[:,1]

def main():
    df = pd.read_parquet(PANEL_PATH)
    orders = df["orders"].astype(int).values
    aov = df["aov"].astype(float).values
    aov = aov[np.isfinite(aov)]
    aov = aov[aov > 0]

    r, p = fit_orders_negbin_mom(orders)
    s, scale = fit_aov_lognormal(aov)

    rows = []
    for nu in NU_LIST:
        for rho in RHO_GRID:
            uo, ua = tcopula_uv(N_MC, rho=rho, nu=nu, seed=123)
            o, a = sample_marginals(N_MC, r, p, s, scale, uo, ua)
            rev = o * a
            v, c = var_cvar(rev, ALPHA)
            rows.append({"nu": nu, "rho": rho, "N": N_MC, "VaR_0.05": v, "CVaR_0.05": c})

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    print("\n=== t-copula nu-sweep (VaR/CVaR) ===")
    print(out.to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")

if __name__ == "__main__":
    main()
