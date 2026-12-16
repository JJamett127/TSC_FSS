"""Memberships versus non-fuzzy bases of the same antecedent variables (Supplementary Table S8)
and versus unnormalized Gaussian bumps (main text).

Usage: python run_equivalent_basis.py [replicates]
"""
import pathlib, sys, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import SplineTransformer, PolynomialFeatures
HERE = pathlib.Path(__file__).resolve().parent
exec(open(HERE / "tscfss_setup.py").read())
exec(open(HERE / "bench_b2.py").read())
exec(open(HERE / "rbf_compare.py").read())


def fit_basis(ytr, atr, xtr, kind, mults=(30., 480., 1920.)):
    """Shared basis H(x), moderator basis b and penalty multipliers as in TS-C; the localized block is
    omega (normalized memberships), 'poly' (quadratic polynomial in the selected antecedent features, 9 columns),
    'spline' (additive quadratic B-splines of the same features, 9 columns) or none ('anchor')."""
    fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0, K0, H0, RIDGE), seed + 1000).fit_residualized(ytr, atr, xtr)
    prep = f23.prepare_subspace(fz, xtr, atr, KQ, LB, False)
    sel = fz.selected_features_
    ztr = fz._features(xtr)[:, sel]; mu_, sd_ = ztr.mean(0), ztr.std(0) + 1e-12
    zs = lambda xq: (fz._features(xq)[:, sel] - mu_) / sd_
    if kind == "poly":
        pf = PolynomialFeatures(2, include_bias=False).fit(zs(xtr)); gen = lambda xq: pf.transform(zs(xq))
    elif kind == "spline":
        st = SplineTransformer(n_knots=3, degree=2, include_bias=False).fit(zs(xtr)); gen = lambda xq: st.transform(zs(xq))

    def blocks(xq):
        g, b, w, *_ = prep.transform_components(xq)
        g, b = np.asarray(g, float), np.asarray(b, float)
        if kind == "anchor": return [g]
        loc = np.asarray(w, float) if kind == "omega" else gen(xq)
        mod = (loc[:, :, None] * b[:, None, :]).reshape(len(xq), -1)
        return [g, loc, mod]
    B = blocks(xtr); cols = [atr[:, None] * Bk for Bk in B]; X = np.column_stack(cols); n = len(ytr); pen = []
    for k, Ck in enumerate(cols):
        sc = max(float(np.sum(Ck ** 2) / (n * Ck.shape[1])), 1e-12); p = np.full(Ck.shape[1], mults[k] * sc)
        if k == 0: p[0] = 0.0
        pen.append(p)
    coef = np.linalg.lstsq(X.T @ X + np.diag(np.concatenate(pen)), X.T @ ytr, rcond=None)[0]
    return lambda xq: np.column_stack(blocks(xq)) @ coef


reps = int(sys.argv[1]) if len(sys.argv) > 1 else 25
rows = []
for cond in COND:
    for rep in range(1, reps + 1):
        rng = np.random.default_rng([20261216, COND.index(cond), rep]); A, V, target, EV, EA = generate(cond, rng); tr, ev = partition(cond, rng)
        nu = eng._f29_c10l_shared_nuisance_with_splits(y=V[tr], a=A[tr], x=x[tr], groups=grp_[tr], seed=seed + rep)
        ytr, atr = np.asarray(nu["y_tilde"]), np.asarray(nu["a_tilde"])
        fits = {k: fit_basis(ytr, atr, x[tr], k) for k in ["omega", "anchor", "poly", "spline"]}
        fits["rbf"] = fit_local(ytr, atr, x[tr], "rbf")
        for k, f in fits.items():
            gh = f(x[ev])
            rows.append({"condition": cond, "replicate": rep, "model": k, "rmse": float(np.sqrt(np.mean((gh - target[ev]) ** 2))),
                         "spearman": float(stats.spearmanr(gh, target[ev]).statistic)})
pd.DataFrame(rows).to_csv(OUTROOT / "benchmark_B2_equivalent_basis.csv", index=False)
print("saved", OUTROOT / "benchmark_B2_equivalent_basis.csv")
