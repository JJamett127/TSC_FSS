# Split-sample TS-C and Wald test of the fuzzy increment (run inside the kernel after the setup cell).
# Design (antecedents, centres, contrasts, knots, moderator scaling) is fitted on half A of the systems;
# on half B the nuisances are cross-fitted by system and the slope coefficients are estimated
# without penalty, with cluster-robust (system) covariance. H0: membership block coefficients = 0,
# i.e. the sigma^2-weighted projection of gamma onto span(d) already lies in span(H).
import numpy as np
from scipy import stats

def _design_blocks(fz_A, prep_A, xq):
    g, b, w, u, qraw, mraw, *_ = prep_A.transform_components(xq)
    return np.asarray(g, float), np.asarray(u, float), np.asarray(mraw, float)

def _residualize_B(Zb, Ab, Xb, Gb, seed_):
    nu = eng._f29_c10l_shared_nuisance_with_splits(y=Zb, a=Ab, x=Xb, groups=Gb, seed=seed_)
    return np.asarray(nu["y_tilde"]), np.asarray(nu["a_tilde"])

def _ols_cluster(yv, Dm, cl):
    XtX = Dm.T @ Dm
    XtXi = np.linalg.pinv(XtX)
    bhat = XtXi @ Dm.T @ yv
    e = yv - Dm @ bhat
    meat = np.zeros_like(XtX)
    for c in np.unique(cl):
        s = Dm[cl == c].T @ e[cl == c]; meat += np.outer(s, s)
    G = len(np.unique(cl)); n, p = Dm.shape
    adj = G / (G - 1) * (n - 1) / (n - p) if n > p and G > 1 else 1.0
    return bhat, adj * XtXi @ meat @ XtXi

def split_fit(Z, A, X, groups, split_seed, design_residuals=None):
    """Returns per-block estimates and covariance on half B for one random half-split of systems."""
    S = np.unique(groups); r = np.random.default_rng([11, split_seed]); s = S.copy(); r.shuffle(s)
    inA = np.isin(groups, s[: len(s) // 2]); iA, iB = np.flatnonzero(inA), np.flatnonzero(~inA)
    # design on A
    yA, aA = _residualize_B(Z[iA], A[iA], X[iA], groups[iA], seed)
    fz_A = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0, K0, H0, RIDGE), seed + 1000).fit_residualized(yA, aA, X[iA])
    prep_A = f23.prepare_subspace(fz_A, X[iA], aA, KQ, LB, False)
    # estimation on B
    yB, aB = _residualize_B(Z[iB], A[iB], X[iB], groups[iB], seed + 7)
    g, u, m = _design_blocks(fz_A, prep_A, X[iB])
    keep_g = g.std(0) > 1e-10; keep_g[0] = True
    D = np.column_stack([g[:, keep_g], u, m])
    # rank-revealing reduction (columns of B-design), keeping block labels
    blocks = np.r_[np.zeros(keep_g.sum()), np.ones(u.shape[1]), np.full(m.shape[1], 2)]
    scale = np.sqrt((aB[:, None] * D) ** 2).mean(0); scale[scale == 0] = 1
    Dm = aB[:, None] * D / scale
    b, V = _ols_cluster(yB, Dm, groups[iB])
    return {"b": b, "V": V, "blocks": blocks, "nB": len(iB), "GB": len(np.unique(groups[iB]))}

def wald(b, V, idx):
    bw = b[idx]; Vw = V[np.ix_(idx, idx)]
    w_, U_ = np.linalg.eigh((Vw + Vw.T) / 2); keep = w_ > w_.max() * 1e-8
    inv = (U_[:, keep] / w_[keep]) @ U_[:, keep].T
    W = float(bw @ inv @ bw); df = int(keep.sum())
    return W, df, float(stats.chi2.sf(W, df))

def d1_combine(est_list, idx):
    """Rubin/Li-Raghunathan-Rubin D1 statistic for a block across imputations."""
    m = len(est_list); Q = np.array([e["b"][idx] for e in est_list]); Ubar = np.mean([e["V"][np.ix_(idx, idx)] for e in est_list], 0)
    qbar = Q.mean(0); B = np.cov(Q.T, ddof=1) if m > 1 else np.zeros_like(Ubar)
    w_, U_ = np.linalg.eigh((Ubar + Ubar.T) / 2); keep = w_ > w_.max() * 1e-8
    inv = (U_[:, keep] / w_[keep]) @ U_[:, keep].T; k = int(keep.sum())
    r = (1 + 1 / m) * np.trace(B @ inv) / k
    D1 = float(qbar @ inv @ qbar) / (k * (1 + r))
    t = k * (m - 1)
    v = 4 + (t - 4) * (1 + (1 - 2 / t) / r) ** 2 if t > 4 else t * (1 + 1 / k) * (1 + 1 / r) ** 2 / 2
    return D1, k, float(stats.f.sf(D1, k, v)), float(r)

def wcr_pvalue(yv, Dm, cl, idx, B=199, rng=None):
    """Wild cluster restricted (Rademacher, by system) bootstrap p-value for H0: coefficients idx = 0."""
    rng = np.random.default_rng(0) if rng is None else rng
    b, V = _ols_cluster(yv, Dm, cl); W0 = wald(b, V, idx)[0]
    rest = np.setdiff1d(np.arange(Dm.shape[1]), idx); Dr = Dm[:, rest]
    br = np.linalg.pinv(Dr.T @ Dr) @ Dr.T @ yv; fit = Dr @ br; er = yv - fit
    labs, inv = np.unique(cl, return_inverse=True); cnt = 0
    for _ in range(B):
        v = rng.choice([-1.0, 1.0], len(labs))[inv]
        bs, Vs = _ols_cluster(fit + er * v, Dm, cl)
        if wald(bs, Vs, idx)[0] >= W0: cnt += 1
    return (1 + cnt) / (B + 1), W0
