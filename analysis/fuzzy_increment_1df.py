"""One-degree-of-freedom test of the fuzzy increment with small-sample cluster-robust inference.

On half A of the systems the fuzzy increment is learned as the direction
    delta_A(x) = gamma_TS-C,A(x) - gamma_shared-basis,A(x),
the difference between TS-C and the same model without memberships (direct penalized solve).
On half B the nuisances are cross-fitted by system and the residualized outcome is regressed, without penalty,
on a~ * H(x) (shared basis fixed on A) and a~ * delta_A(x). H0: the coefficient of delta_A is 0, i.e. the
membership-induced direction adds nothing to the shared basis; H1 (one-sided): coefficient > 0.
Variance: CR2 (bias-reduced linearization) by system, with Bell-McCaffrey / Satterthwaite degrees of freedom
(Pustejovsky and Tipton, 2018). The p-values of five random half-splits are combined as min(1, 2 x median).
Executed after tscfss_setup.py, mi_boot.py (library part) and split_wald.py.
"""
import numpy as np
from scipy import stats


def fit_rh(ytr, atr, xtr, R, h, kind="omega", mults=(30., 480., 1920.)):
    """Direct penalized solve of TS-C with R rules and width h; kind 'omega' (with memberships) or 'anchor'."""
    fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R, K0, h, RIDGE), seed + 1000).fit_residualized(ytr, atr, xtr)
    prep = f23.prepare_subspace(fz, xtr, atr, KQ, LB, False)

    def blocks(xq):
        g, b, w, *_ = prep.transform_components(xq); g, b, w = (np.asarray(v, float) for v in (g, b, w))
        if kind == "anchor": return [g]
        return [g, w, (w[:, :, None] * b[:, None, :]).reshape(len(xq), -1)]
    B = blocks(xtr); cols = [atr[:, None] * Bk for Bk in B]; X = np.column_stack(cols); n = len(ytr); pen = []
    for k, Ck in enumerate(cols):
        sc = max(float(np.sum(Ck ** 2) / (n * Ck.shape[1])), 1e-12); p = np.full(Ck.shape[1], mults[k] * sc)
        if k == 0: p[0] = 0.0
        pen.append(p)
    coef = np.linalg.lstsq(X.T @ X + np.diag(np.concatenate(pen)), X.T @ ytr, rcond=None)[0]
    return lambda xq: np.column_stack(blocks(xq)) @ coef


def cr2_t(yv, X, cl, j):
    """OLS coefficient j with CR2 standard error and Bell-McCaffrey (Satterthwaite) degrees of freedom."""
    n, p = X.shape; XtXi = np.linalg.pinv(X.T @ X); b = XtXi @ X.T @ yv; e = yv - X @ b
    H = X @ XtXi @ X.T; IH = np.eye(n) - H; c = XtXi[:, j]
    labs = np.unique(cl); U = []; vc = 0.0
    for g in labs:
        ig = np.flatnonzero(cl == g); Hg = H[np.ix_(ig, ig)]
        w_, Q = np.linalg.eigh(np.eye(len(ig)) - Hg); w_ = np.clip(w_, 1e-12, None)
        Ag = (Q / np.sqrt(w_)) @ Q.T                       # (I - H_gg)^(-1/2)
        pg = Ag @ X[ig] @ c                                # contribution weights of cluster g
        vc += float(pg @ e[ig]) ** 2
        ug = IH[:, ig] @ pg; U.append(ug)                  # for the Satterthwaite approximation
    U = np.array(U); M = U @ U.T
    df = float(np.trace(M) ** 2 / np.sum(M ** 2))
    se = np.sqrt(vc); t = b[j] / se
    return float(b[j]), float(se), float(t), df


def one_split_1df(Zv, Av, groups, sp, R=None, h=None):
    R = R0 if R is None else R; h = H0 if h is None else h
    S = np.unique(groups); r = np.random.default_rng([11, sp]); s = S.copy(); r.shuffle(s)
    inA = np.isin(groups, s[: len(s) // 2]); iA, iB = np.flatnonzero(inA), np.flatnonzero(~inA)
    yA, aA = _residualize_B(Zv[iA], Av[iA], x[iA], groups[iA], seed)
    f_om, f_an = fit_rh(yA, aA, x[iA], R, h, "omega"), fit_rh(yA, aA, x[iA], R, h, "anchor")
    fzA = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R, K0, h, RIDGE), seed + 1000).fit_residualized(yA, aA, x[iA])
    prepA = f23.prepare_subspace(fzA, x[iA], aA, KQ, LB, False)
    g, u, m = _design_blocks(fzA, prepA, x[iB]); keep = g.std(0) > 1e-10; keep[0] = True
    dlt = f_om(x[iB]) - f_an(x[iB])
    yB, aB = _residualize_B(Zv[iB], Av[iB], x[iB], groups[iB], seed + 7)
    X = np.column_stack([aB[:, None] * g[:, keep], aB * dlt])
    X = X / np.where(X.std(0) > 0, np.sqrt((X ** 2).mean(0)), 1.0)
    b, se, t, df = cr2_t(yB, X, groups[iB], X.shape[1] - 1)
    return {"coef": b, "se": se, "t": t, "df": df, "p_one": float(stats.t.sf(t, df)), "p_two": float(2 * stats.t.sf(abs(t), df)),
            "sd_delta": float(np.std(dlt)), "GB": len(np.unique(groups[iB]))}


def combine_splits(res):
    P = np.array([r["p_one"] for r in res]); return float(min(1.0, 2 * np.median(P)))
