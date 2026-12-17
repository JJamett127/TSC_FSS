"""Sensitivity analyses of the application requested in review:
  positivity  - how much of the exposure is explained by the covariates and how much residual variation is
                within systems; per-profile support of the Q10 and Q50 precipitation levels;
  mixed       - multiple imputation of censored values from a censored normal model with a random intercept
                per system (Gibbs sampler), point estimates over 20 imputations and a system-cluster bootstrap;
  spatial     - cluster bootstrap by CHIRPS 0.05-degree cell and by municipality.
Executed after tscfss_setup.py and the library part of mi_boot.py. MODE selects the analysis; B the replicates.
"""
import os, numpy as np, pandas as pd
from scipy import stats

MODE = os.environ.get("MODE", "positivity"); NB = int(os.environ.get("B", "200"))


# ---------------------------------------------------------------- censored random-intercept imputation (Gibbs)
def gibbs_impute(Yv, xx, aa, cb, Ub, gg, rng, n_draws=20, burn=500, thin=50, state=None):
    """Draws of log(1+Y) with censored values imputed from Z = D b + u_s + e, u_s ~ N(0, tau2), e ~ N(0, s2)."""
    Z = np.log1p(np.where(cb, np.exp(Ub) - 1, Yv)).astype(float); D = design(xx, aa)
    labs, gi = np.unique(gg, return_inverse=True); S = len(labs); ns = np.bincount(gi, minlength=S)
    DtDi = np.linalg.inv(D.T @ D); Lc = np.linalg.cholesky(DtDi)
    if state is None:
        b = DtDi @ D.T @ Z; u = np.zeros(S); s2 = float(np.var(Z - D @ b)); t2 = s2 / 2
    else:
        b, u, s2, t2 = state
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
    return out, (b, u, s2, t2)


if MODE == "positivity":
    lf = max(3, min(10, len(y) // 25))
    r2_oof = 1 - np.var(at) / np.var(a)
    sys_mean = pd.Series(at).groupby(grp_).transform("mean").to_numpy()
    between = np.var(sys_mean) / np.var(at)
    # share of exposure variance explained by system and calendar month alone
    dfa = pd.DataFrame({"A": a, "s": grp_, "ym": dev["sample_date"].astype(str).str[:7] if "sample_date" in dev else 0})
    X_fe = pd.get_dummies(dfa[["s", "ym"]].astype(str), drop_first=True).to_numpy(float)
    X_fe = np.column_stack([np.ones(len(a)), X_fe]); bfe = np.linalg.lstsq(X_fe, a, rcond=None)[0]
    r2_fe = 1 - np.var(a - X_fe @ bfe) / np.var(a)
    # per-profile support: conditional mean and SD of A given X (Extra Trees on A and on squared residuals)
    m_full = eng._f29_c10l_extra_trees(seed=seed + 202, min_samples_leaf=lf).fit(x, a)
    v_full = eng._f29_c10l_extra_trees(seed=seed + 303, min_samples_leaf=lf).fit(x, at ** 2)
    mp = m_full.predict(xref); sp = np.sqrt(np.clip(v_full.predict(xref), 1e-6, None))
    zq = {k: (v - mp) / sp for k, v in QL.items()}
    out = {"n": len(a), "systems": len(np.unique(grp_)), "sd_A": float(np.std(a)), "sd_A_resid": float(np.std(at)),
           "R2_oof_m": float(r2_oof), "between_system_share_of_resid_var": float(between), "R2_system_and_month_FE": float(r2_fe)}
    for c in [1.0, 1.5, 2.0]:
        out[f"share_profiles_Q10_Q50_within_{c}sd"] = float(np.mean((np.abs(zq["Q10"]) <= c) & (np.abs(zq["Q50"]) <= c)))
        out[f"share_profiles_Q10_Q90_within_{c}sd"] = float(np.mean((np.abs(zq["Q10"]) <= c) & (np.abs(zq["Q90"]) <= c)))
    out["median_profile_sd_A"] = float(np.median(sp)); out["median_abs_z_Q10"] = float(np.median(np.abs(zq["Q10"])))
    out["median_abs_z_Q50"] = float(np.median(np.abs(zq["Q50"])))
    pd.Series(out).to_csv(OUTROOT / "positivity_summary.csv", header=["value"])
    print(pd.Series(out).round(4).to_string())

if MODE == "mixed":
    rng = np.random.default_rng(20261217)
    draws, st = gibbs_impute(Y, x, a, cen, U, grp_, rng)
    b, u, s2, t2 = st; print("ICC (latent log scale):", round(t2 / (t2 + s2), 3), flush=True)
    G, T = [], []
    for Yk in draws:
        g, conc = fit_predict(Yk, x, a, grp_); G.append(g); T.append(conc["Q50"] - conc["Q10"])
    np.savez(OUTROOT / "mixed_point.npz", G=np.array(G), T=np.array(T), icc=t2 / (t2 + s2))
    systems = np.unique(grp_); TB = []
    for bb in range(NB):
        r = np.random.default_rng([20261217, bb]); draw = r.choice(systems, size=len(systems), replace=True)
        idx = np.concatenate([np.where(grp_ == s)[0] for s in draw])
        lab = np.concatenate([np.repeat(f"{s}_{j}", (grp_ == s).sum()) for j, s in enumerate(draw)])
        try:
            dk, _ = gibbs_impute(Y[idx], x[idx], a[idx], cen[idx], U[idx], lab, r, n_draws=1, burn=200, thin=1)
            g, conc = fit_predict(dk[0], x[idx], a[idx], lab); TB.append(conc["Q50"] - conc["Q10"])
        except Exception as e:
            print("fail", bb, type(e).__name__, str(e)[:80], flush=True)
        if bb % 25 == 0: print("boot", bb, flush=True)
    np.save(OUTROOT / "mixed_boot.npy", np.array(TB))

if MODE == "spatial":
    from pathlib import Path
    cell = np.array([f"{int(np.floor(lo / 0.05))}_{int(np.floor(la / 0.05))}" for lo, la in zip(dev["m6_static_lon"], dev["m6_static_lat"])])
    src_ = pd.read_csv(ROOT / "PRE_TSC_AGUA_090726_OUT/data/paneles_causales_m6_finales/m6_p1_precip_nitratos_final.csv", low_memory=False)
    com_map = src_.dropna(subset=["m6_static_comuna"]).groupby("ID_SSR")["m6_static_comuna"].agg(lambda s: s.mode().iat[0])
    comuna = dev["ID_SSR"].map(com_map).fillna("NA").astype(str).to_numpy()
    res = {}
    for name, cl in [("chirps_cell", cell), ("municipality", comuna)]:
        labs = np.unique(cl); TB = []
        for bb in range(NB):
            r = np.random.default_rng([20261218, bb, len(labs)]); draw = r.choice(labs, size=len(labs), replace=True)
            idx = np.concatenate([np.where(cl == c)[0] for c in draw])
            lab = np.concatenate([np.char.add(grp_[cl == c], f"_{j}") for j, c in enumerate(draw)])
            try:
                Yk = impute(Y[idx], x[idx], a[idx], cen[idx], U[idx], r)
                g, conc = fit_predict(Yk, x[idx], a[idx], lab); TB.append(conc["Q50"] - conc["Q10"])
            except Exception as e:
                print("fail", name, bb, type(e).__name__, str(e)[:80], flush=True)
            if bb % 25 == 0: print(name, "boot", bb, flush=True)
        np.save(OUTROOT / f"spatial_boot_{name}.npy", np.array(TB)); res[name] = len(labs)
    print("clusters:", res)
