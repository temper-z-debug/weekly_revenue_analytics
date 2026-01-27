# scripts/utils/sim_utils.py
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.stats import norm as sp_norm


def gaussian_copula_normals(n: int, rho: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    rho = float(np.clip(rho, -1.0, 1.0))
    z1 = rng.normal(size=n)
    eps = rng.normal(size=n)
    z2 = rho * z1 + np.sqrt(max(1.0 - rho * rho, 0.0)) * eps
    return z1, z2


def build_or_load_gamma_ref(cache_path: Path, k: float, theta: float, n_ref: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if cache_path.exists():
        data = np.load(cache_path)
        ref = data["ref"]
        qs = data["qs"]
        meta = json.loads(str(data["meta"].item()))
        ok = (
            ref.ndim == 1
            and qs.ndim == 1
            and ref.size == qs.size
            and meta.get("k") == float(k)
            and meta.get("theta") == float(theta)
            and meta.get("n_ref") == int(n_ref)
            and meta.get("seed") == int(seed)
        )
        if ok and ref.size >= 10_000:
            return ref, qs

    rng = np.random.default_rng(seed)
    ref = rng.gamma(shape=k, scale=theta, size=n_ref)
    ref.sort()
    qs = np.linspace(0.0, 1.0, ref.size, endpoint=True)
    meta = {"k": float(k), "theta": float(theta), "n_ref": int(n_ref), "seed": int(seed)}
    np.savez_compressed(cache_path, ref=ref, qs=qs, meta=json.dumps(meta))
    return ref, qs


def gamma_ppf_from_ref(u: np.ndarray, ref_sorted: np.ndarray, qs: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    u = np.clip(u, 0.0, 1.0)
    return np.interp(u, qs, ref_sorted)


def var_cvar_from_samples(x: np.ndarray, alpha: float) -> tuple[float, float]:
    q = float(np.quantile(x, alpha))
    tail = x[x <= q]
    cvar = float(tail.mean()) if tail.size else q
    return q, cvar


def norm_cdf(z: np.ndarray) -> np.ndarray:
    return sp_norm.cdf(z)
