"""System-cluster bootstrap of TS-C in the nitrate records, and sensitivity analyses of the application
(main Table 5; Supplementary Tables S6 and S9).

When a system is drawn more than once, all its copies are assigned to the same fold of the cross-fitting, so that a
model is never evaluated on a system that it was fitted to.

Usage
    python bootstrap_systems.py point VARIANT        point estimates (20 imputed data sets, or one data set)
    python bootstrap_systems.py boot VARIANT B0 B1   replicates B0 to B1-1 (the article used 0 to 2000); blocks can run in parallel
    python bootstrap_systems.py summary              summaries of all the variants found in the output folder

Variants
    primary        censored normal imputation, resampling systems
    interactions   imputation model with the six rainfall-covariate interactions
    intercept      imputation model with an intercept for each system (Gibbs sampling)
    limit          censored values at their limit
    cell           primary imputation, resampling CHIRPS 0.05-degree cells
    municipality   primary imputation, resampling municipalities
    sqrt2, half    limit divided by the square root of 2 or by 2 (point estimates only)
    excluded       censored values excluded (point estimates only)
Each replicate has its own seed, so the results do not depend on how the replicates are split into blocks.
"""
import sys, pathlib, numpy as np, pandas as pd
from scipy import stats
ARGS = sys.argv[1:] or ["summary"]
sys.argv = ["mi_boot.py", "lib"]
exec(open(pathlib.Path(__file__).with_name("mi_boot.py")).read())
OUT = OUTROOT / "bootstrap"; OUT.mkdir(parents=True, exist_ok=True)
LEVELS = ["Q10", "Q50", "Q90"]
CONTRASTS = {"Q50 vs Q10": (1, 0), "Q90 vs Q50": (2, 1), "Q90 vs Q10": (2, 0)}
BOOT = ["primary", "interactions", "intercept", "limit", "cell", "municipality"]
design_main = design


def design_interactions(xx, aa):
    xs = (xx - x.mean(0)) / x.std(0); as_ = (aa - a.mean()) / a.std()
    return np.column_stack([np.ones(len(aa)), xs, as_, xs * as_[:, None]])


# ---------------------------------------------------------------- censored random-intercept imputation (Gibbs)
def gibbs_impute(Yv, xx, aa, cb, Ub, gg, rng, n_draws=20, burn=500, thin=50):
    """Draws of log(1+Y) with censored values imputed from Z = D b + u_s + e, u_s ~ N(0, tau2), e ~ N(0, s2)."""
    Z = np.log1p(np.where(cb, np.exp(Ub) - 1, Yv)).astype(float); D = design(xx, aa)
    labs, gi = np.unique(gg, return_inverse=True); S = len(labs); ns = np.bincount(gi, minlength=S)
    DtDi = np.linalg.inv(D.T @ D); Lc = np.linalg.cholesky(DtDi)
    b = DtDi @ D.T @ Z; u = np.zeros(S); s2 = float(np.var(Z - D @ b)); t2 = s2 / 2
    out = []; n = len(Z)
    for it in range(burn + n_draws * thin):
        mu = D @ b + u[gi]; sd = np.sqrt(s2)
        if cb.any():   # truncated normal below the reporting limit
            hi = (Ub[cb] - mu[cb]) / sd
            Z[cb] = mu[cb] + sd * stats.truncnorm.rvs(-np.inf, hi, random_state=rng)
        b = DtDi @ D.T @ (Z - u[gi]) + np.sqrt(s2) * Lc @ rng.standard_normal(D.shape[1])
        r = Z - D @ b
        prec = 1 / t2 + ns / s2; m_ = (np.bincount(gi, weights=r, minlength=S) / s2) / prec
        u = m_ + rng.standard_normal(S) / np.sqrt(prec)
        e = r - u[gi]; s2 = 1 / rng.gamma(n / 2, 2 / float(e @ e))
        t2 = 1 / rng.gamma(0.5 * S + 0.5, 2 / float(u @ u + 0.01))
        if it >= burn and (it - burn) % thin == 0:
            out.append(np.expm1(Z.copy()))
    return out, t2 / (t2 + s2)


def units(variant):
    if variant == "cell":
        lon, lat = x[:, feat.index("m6_static_lon")], x[:, feat.index("m6_static_lat")]
        return np.array([f"{int(np.floor(lo / 0.05))}_{int(np.floor(la / 0.05))}" for lo, la in zip(lon, lat)])
    if variant == "municipality":
        if SYN: sys.exit("The synthetic data have no municipality.")
        com = src.dropna(subset=["m6_static_comuna"]).groupby("ID_SSR")["m6_static_comuna"].agg(lambda s: s.mode().iat[0])
        return dev["ID_SSR"].map(com).fillna("NA").astype(str).to_numpy()
    return grp_


def predict(Yv, xx, aa, gg):
    conc = fit_predict(Yv, xx, aa, gg)[1]
    return np.array([conc[q] for q in LEVELS])            # levels x profiles, mg/L


def point(variant):
    global design
    if variant in ("limit", "sqrt2", "half"):
        return predict(np.where(cen, LIM / {"limit": 1.0, "sqrt2": np.sqrt(2), "half": 2.0}[variant], Y), x, a, grp_)[None]
    if variant == "excluded":
        return predict(Y[~cen], x[~cen], a[~cen], grp_[~cen])[None]
    if variant == "intercept":
        sets, icc = gibbs_impute(Y, x, a, cen, U, grp_, np.random.default_rng(20261217)); print("ICC (latent log scale):", round(icc, 3))
    else:
        design = design_interactions if variant == "interactions" else design_main
        rng = np.random.default_rng(20261215); sets = (impute(Y, x, a, cen, U, rng) for _ in range(20))
    return np.array([predict(Yk, x, a, grp_) for Yk in sets])


def replicate(b, variant):
    global design
    unit = units(variant); labels = np.unique(unit)
    r = np.random.default_rng({"cell": [20261218, b, len(labels)], "municipality": [20261218, b, len(labels)],
                               "intercept": [20261217, b]}.get(variant, [20261215, b]))
    rows = [np.flatnonzero(unit == s) for s in r.choice(labels, size=len(labels), replace=True)]
    i = np.concatenate(rows)
    if variant == "limit":
        Yk = np.where(cen[i], LIM[i], Y[i])
    elif variant == "intercept":                          # each copy has its own intercept in the imputation
        copy = np.concatenate([np.full(len(f), j) for j, f in enumerate(rows)])
        Yk = gibbs_impute(Y[i], x[i], a[i], cen[i], U[i], copy, r, n_draws=1, burn=200, thin=1)[0][0]
    else:
        design = design_interactions if variant == "interactions" else design_main
        Yk = impute(Y[i], x[i], a[i], cen[i], U[i], r)
    return predict(Yk, x[i], a[i], grp_[i])               # the original system label keeps its copies in one fold


def read_boot(variant):
    files = sorted((OUT / variant).glob("block_*.npz"))
    if not files: return None
    z = [np.load(f) for f in files]; ids = np.concatenate([k["ids"] for k in z]); o = np.argsort(ids)
    return np.concatenate([k["C"] for k in z])[o].astype(float), sum(len(k["failed"]) for k in z)


def summary():
    pts = {f.stem[6:]: np.load(f) for f in sorted(OUT.glob("point_*.npy"))}
    slope = {v: ((np.log1p(c[:, 2]) - np.log1p(c[:, 0])) / (QL["Q90"] - QL["Q10"]) * 100).mean(0) for v, c in pts.items()}
    rows = []
    for v, c in pts.items():
        C = c.mean(0); row = {"variant": v, "mean_slope_per_100mm": slope[v].mean(), "Q50_vs_Q10": (C[1] - C[0]).mean(),
                              "Q90_vs_Q10": (C[2] - C[0]).mean(), "share_positive_slopes": (slope[v] > 0).mean()}
        for ref in ("limit", "primary"):
            row[f"corr_with_{ref}"] = np.corrcoef(slope[v], slope[ref])[0, 1] if ref in slope else np.nan
        rows.append(row)
    if rows: pd.DataFrame(rows).to_csv(OUTROOT / "sensitivity_point_estimates.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
    rows = []
    for v in BOOT:
        base = "primary" if v in ("cell", "municipality") else v; z = read_boot(v)
        if z is None or base not in pts: continue
        C, failed = z; E = pts[base].mean(0); div = int(((C > 200).any((1, 2)) | (C < 0).any((1, 2))).sum())
        for k, (u, w) in CONTRASTS.items():
            T = C[:, u] - C[:, w]; m = T.mean(1); lo, hi = np.percentile(m, [2.5, 97.5]); plo, phi = np.percentile(T, [2.5, 97.5], axis=0)
            rows.append({"variant": v, "contrast": k, "valid": len(C), "rejected": failed, "divergent": div, "estimate": (E[u] - E[w]).mean(),
                         "lower": lo, "upper": hi, "width": hi - lo, "median_replicates": np.median(m),
                         "profiles_above_zero": int((plo > 0).sum()), "profiles_below_zero": int((phi < 0).sum())})
    if rows: pd.DataFrame(rows).to_csv(OUTROOT / "bootstrap_contrasts.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())


if ARGS[0] == "point":
    np.save(OUT / f"point_{ARGS[1]}.npy", point(ARGS[1]))
elif ARGS[0] == "boot":
    v, b0, b1 = ARGS[1], int(ARGS[2]), int(ARGS[3]); (OUT / v).mkdir(exist_ok=True); C, ids, failed = [], [], []
    for b in range(b0, b1):
        try:
            C.append(replicate(b, v).astype(np.float32)); ids.append(b)
        except Exception as e:                            # fits rejected by the numerical audit
            failed.append(f"{b}: {type(e).__name__}: {str(e)[:150]}"); print("rejected", failed[-1], flush=True)
    np.savez_compressed(OUT / v / f"block_{b0:05d}_{b1:05d}.npz", C=np.array(C, np.float32).reshape(len(C), 3, len(xref)),
                        ids=np.array(ids, int), failed=np.array(failed, str))
else:
    summary()
