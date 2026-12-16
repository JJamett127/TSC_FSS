# Plasmode size/power of the adapted BLP/GATES tests on the first imputed data set (run as a script).
import sys, os, pathlib, numpy as np, pandas as pd, warnings
from scipy import stats
warnings.filterwarnings("ignore")
sys.argv = ["mi_boot.py", "lib"]
exec(open(pathlib.Path(__file__).with_name("mi_boot.py")).read())
rng_i = np.random.default_rng(20261215); Z0 = np.log1p(impute(Y, x, a, cen, U, rng_i))
LEAF = max(3, min(10, len(Z0) // 25)); ugrp = np.unique(grp_)
def partition(ps):
    r = np.random.default_rng(ps); s = ugrp.copy(); r.shuffle(s); fo = {v: i % 5 for i, v in enumerate(s)}
    return np.array([fo[v] for v in grp_])
def cr_ols(Xd, yv, cl):
    XtX_inv = np.linalg.inv(Xd.T @ Xd); b = XtX_inv @ Xd.T @ yv; e = yv - Xd @ b
    meat = np.zeros((Xd.shape[1],) * 2)
    for gname in np.unique(cl):
        m_ = cl == gname; s = Xd[m_].T @ e[m_]; meat += np.outer(s, s)
    n, p, nG = len(yv), Xd.shape[1], len(np.unique(cl))
    return b, (nG / (nG - 1)) * ((n - 1) / (n - p)) * XtX_inv @ meat @ XtX_inv, nG
def blp_once(z, ps):
    folds = partition(ps); zt = np.full(len(z), np.nan); att = zt.copy(); g = zt.copy()
    for k in range(5):
        tr, te = folds != k, folds == k
        qm = eng._f29_c10l_extra_trees(seed=seed + 101, min_samples_leaf=LEAF).fit(x[tr], z[tr]); mm_ = eng._f29_c10l_extra_trees(seed=seed + 202, min_samples_leaf=LEAF).fit(x[tr], a[tr])
        zt[te] = z[te] - qm.predict(x[te]); att[te] = a[te] - mm_.predict(x[te])
    for k in range(5):
        tr, te = folds != k, folds == k
        fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0, K0, H0, RIDGE), seed + 1000).fit_residualized(zt[tr], att[tr], x[tr])
        ft = eng._f29_c04b_fit_local4_engine(f23_module=f23, fuzzy=fz, y_tilde=zt[tr], a_tilde=att[tr], x_train=x[tr], ess_adaptive=False)
        g[te] = gamma(fz, ft, x[te])
    gc = g - g.mean(); b, V, nG = cr_ols(np.column_stack([np.ones_like(att), att, att * gc]), zt, grp_); df = nG - 1
    p_b2 = 2 * stats.t.sf(abs(b[2] / np.sqrt(V[2, 2])), df)
    q = np.quantile(g, [.25, .5, .75]); G4 = np.digitize(g, q)
    bg, Vg, _ = cr_ols(np.column_stack([np.ones_like(att)] + [att * (G4 == j) for j in range(4)]), zt, grp_)
    c = np.array([0, -1, 0, 0, 1]); d, sd = c @ bg, np.sqrt(c @ Vg @ c)
    return b[2], p_b2, 2 * stats.t.sf(abs(d / sd), df)
# generating model from the first imputed data set
nu = eng._f29_c10l_shared_nuisance_with_splits(y=Z0, a=a, x=x, groups=grp_, seed=seed); yt0, at0 = np.asarray(nu["y_tilde"]), np.asarray(nu["a_tilde"])
fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0, K0, H0, RIDGE), seed + 1000).fit_residualized(yt0, at0, x)
ft = eng._f29_c04b_fit_local4_engine(f23_module=f23, fuzzy=fz, y_tilde=yt0, a_tilde=at0, x_train=x, ess_adaptive=False)
g_obs = gamma(fz, ft, x); qhat = Z0 - yt0; mhat = a - at0; eps = yt0 - g_obs * at0; gbar = g_obs.mean()
SC = {"null": np.full_like(g_obs, gbar), "fitted": g_obs, "triple": gbar + 3 * (g_obs - gbar)}
part = int(os.environ.get("PART", "0")); rows = []
for name, gs in SC.items():
    for rep in range(part, 50, 2):
        r = np.random.default_rng([515151, rep]); v = dict(zip(ugrp, r.choice([-1., 1.], len(ugrp)))); vs = np.array([v[s] for s in grp_])
        zs = qhat + gs * (a - mhat) + eps * vs; res = []
        for j in range(10):
            try: res.append(blp_once(zs, 900000 + 100 * rep + j))
            except Exception: pass
        if res:
            R_ = np.array(res); rows.append({"scenario": name, "rep": rep, "b2": np.median(R_[:, 0]), "p_b2": min(1, 2 * np.median(R_[:, 1])), "p_gates": min(1, 2 * np.median(R_[:, 2])), "sd100": 100 * gs.std(), "n_part": len(res)})
    pd.DataFrame(rows).to_csv(OUTROOT / f"plasmode_blp_mi_part{part}.csv", index=False)
print("done", part, flush=True)
