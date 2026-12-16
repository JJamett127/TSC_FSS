import sys, os, pathlib, numpy as np, pandas as pd
from scipy import stats
sys.argv = ["mi_boot.py", "lib"]
exec(open(pathlib.Path(__file__).with_name("mi_boot.py")).read())
k_imp = int(os.environ.get("IMP", "0"))
rng = np.random.default_rng([20261215, 777, k_imp])
Yk = impute(Y, x, a, cen, U, rng)
z = np.log1p(Yk)
LEAF = max(3, min(10, len(z) // 25)); ugrp = np.unique(grp_)
def partition(ps):
    r = np.random.default_rng(ps); s = ugrp.copy(); r.shuffle(s); fo = {v: i % 5 for i, v in enumerate(s)}
    return np.array([fo[v] for v in grp_])
def cr_ols(Xd, yv, cl):
    XtX_inv = np.linalg.inv(Xd.T @ Xd); b = XtX_inv @ Xd.T @ yv; e = yv - Xd @ b
    G = np.unique(cl); meat = np.zeros((Xd.shape[1],) * 2)
    for gname in G:
        m_ = cl == gname; s = Xd[m_].T @ e[m_]; meat += np.outer(s, s)
    n, p, nG = len(yv), Xd.shape[1], len(G)
    V = (nG / (nG - 1)) * ((n - 1) / (n - p)) * XtX_inv @ meat @ XtX_inv
    return b, np.sqrt(np.diag(V)), nG, V
rows = []
for ps in range(100):
    folds = partition(5000 + ps); zt = np.full(len(z), np.nan); att = zt.copy(); g = zt.copy()
    for k in range(5):
        tr, te = folds != k, folds == k
        qm = eng._f29_c10l_extra_trees(seed=seed + 101, min_samples_leaf=LEAF).fit(x[tr], z[tr]); mm_ = eng._f29_c10l_extra_trees(seed=seed + 202, min_samples_leaf=LEAF).fit(x[tr], a[tr])
        zt[te] = z[te] - qm.predict(x[te]); att[te] = a[te] - mm_.predict(x[te])
    try:
        for k in range(5):
            tr, te = folds != k, folds == k
            fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0, K0, H0, RIDGE), seed + 1000).fit_residualized(zt[tr], att[tr], x[tr])
            ft = eng._f29_c04b_fit_local4_engine(f23_module=f23, fuzzy=fz, y_tilde=zt[tr], a_tilde=att[tr], x_train=x[tr], ess_adaptive=False)
            g[te] = gamma(fz, ft, x[te])
    except Exception as e:
        continue
    gc = g - g.mean(); b, se, nG, _ = cr_ols(np.column_stack([np.ones_like(att), att, att * gc]), zt, grp_); df = nG - 1
    q = np.quantile(g, [.25, .5, .75]); G4 = np.digitize(g, q)
    Xg = np.column_stack([np.ones_like(att)] + [att * (G4 == j) for j in range(4)])
    bg, _, _, V = cr_ols(Xg, zt, grp_); c = np.array([0, -1, 0, 0, 1]); d, sd = c @ bg, np.sqrt(c @ V @ c)
    t = stats.t.ppf(0.9875, df)
    rows.append(dict(b1=b[1], b1_lo=b[1] - t * se[1], b1_hi=b[1] + t * se[1], b2=b[2], b2_lo=b[2] - t * se[2], b2_hi=b[2] + t * se[2],
                     p_b2=2 * stats.t.sf(abs(b[2] / se[2]), df), d41=d, d41_lo=d - t * sd, d41_hi=d + t * sd, p_d41=2 * stats.t.sf(abs(d / sd), df)))
df_ = pd.DataFrame(rows); df_.to_csv(OUT / f"blp_imp{k_imp}.csv", index=False)
m_ = df_.median(); print(k_imp, len(df_), "b1/100mm", round(100 * m_.b1, 3), "b2", round(m_.b2, 3), [round(m_.b2_lo, 2), round(m_.b2_hi, 2)], "p_b2", round(min(1, 2 * m_.p_b2), 3),
      "d41/100mm", round(100 * m_.d41, 3), [round(100 * m_.d41_lo, 3), round(100 * m_.d41_hi, 3)], "p_d41", round(min(1, 2 * m_.p_d41), 3), flush=True)
