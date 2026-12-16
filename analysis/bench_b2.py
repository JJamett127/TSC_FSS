# Benchmark B2: semi-synthetic recovery with the final observed-data pipeline (run inside the kernel after setup).
# Generator follows Eqs. (15)-(17) of the manuscript on the 528 development profiles, plus two mechanisms
# that are nonlinear in the exposure. Targets: profile-specific average derivative E[dV/dA | xi].
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import LinearRegression

XI = (x - x.mean(0)) / x.std(0)
def e_fn(xi): return 0.35*xi[:, 0] - 0.20*xi[:, 3] + 0.10*xi[:, 5]
def b0_fn(xi): return 0.35*xi[:, 1] + 0.20*xi[:, 4] + 0.10*xi[:, 5]**2
def nu_fn(xi): return 0.25 + 0.18*np.tanh(0.5*xi[:, 0] - 0.3*xi[:, 1] + 0.2*xi[:, 2]**2) + 0.12*np.sin(xi[:, 0]*xi[:, 1])
def ant_fn(xi): return 0.25 + 0.14*xi[:, 0] - 0.14*np.tanh(1.2*xi[:, 0]) + 0.10*np.sin(xi[:, 1]*xi[:, 2])
COND = ["linear", "stable_nonlinear", "antagonistic", "support_shift", "temporal_shift", "quadratic_in_a", "threshold_in_a"]
EXTREME = np.sqrt((XI**2).sum(1) / 6)

def generate(cond, rng):
    xi = XI; n = len(xi); e = e_fn(xi); sig = np.ones(n)
    if cond == "support_shift": sig = np.where(EXTREME > np.quantile(EXTREME, .7), .25, 1.)
    A = e + sig*rng.standard_normal(n)
    if cond == "linear": g = 0.25 + 0.12*xi[:, 0] - 0.08*xi[:, 1]
    elif cond == "antagonistic": g = ant_fn(xi)
    elif cond == "support_shift": g = nu_fn(xi) + 0.08*np.tanh(xi[:, 3]*xi[:, 4])
    elif cond == "temporal_shift": g = nu_fn(xi) + 0.12*xi[:, 0]*xi[:, 1]
    else: g = nu_fn(xi)
    if cond == "quadratic_in_a":
        f = A + 0.25*A**2; target = g*(1 + 0.5*e); Ef = e + 0.25*(e**2 + sig**2)
    elif cond == "threshold_in_a":
        f = 1.6*np.maximum(A, 0); s = e/sig; target = g*1.6*stats.norm.cdf(s); Ef = 1.6*(e*stats.norm.cdf(s) + sig*stats.norm.pdf(s))
    else:
        f = A; target = g; Ef = e
    V = b0_fn(xi) + g*f + 0.35*rng.standard_normal(n)
    return A, V, target, b0_fn(xi) + g*Ef, e

def partition(cond, rng):
    n = len(XI); ev = np.zeros(n, bool)
    if cond == "support_shift": ev[np.argsort(EXTREME)[-int(round(.3*n)):]] = True
    elif cond == "temporal_shift": ev[np.argsort(XI[:, 0] + 1e-9*rng.standard_normal(n))[-int(round(.3*n)):]] = True
    else: ev[rng.choice(n, int(round(.3*n)), replace=False)] = True
    return ~ev, ev

def rlearner_splines(yt_, at_, xtr, gtr):
    sc = StandardScaler().fit(xtr); sp = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit(sc.transform(xtr))
    phi = lambda xq: np.column_stack([np.ones(len(xq)), sp.transform(sc.transform(xq))])
    P = phi(xtr); D = at_[:, None]*P
    best = None
    for lam in [1e-2, 1e-1, 1, 10, 100]:
        loss = 0; fo = np.array([hash(s) % 5 for s in gtr])
        for k in range(5):
            tr = fo != k; Dk = D[tr]; c = np.linalg.solve(Dk.T@Dk + lam*np.eye(D.shape[1]), Dk.T@yt_[tr])
            loss += np.sum((yt_[~tr] - D[~tr]@c)**2)
        if best is None or loss < best[0]: best = (loss, lam)
    c = np.linalg.solve(D.T@D + best[1]*np.eye(D.shape[1]), D.T@yt_)
    return lambda xq: phi(xq)@c

def run_rep(cond, rep, with_cf=True):
    rng = np.random.default_rng([20261216, COND.index(cond), rep])
    A, V, target, EV, EA = generate(cond, rng); tr, ev = partition(cond, rng)
    gtr = grp_[tr]
    nu = eng._f29_c10l_shared_nuisance_with_splits(y=V[tr], a=A[tr], x=x[tr], groups=gtr, seed=seed + rep)
    ytr, atr = np.asarray(nu["y_tilde"]), np.asarray(nu["a_tilde"])
    models = {"TS-C": lambda: fit_variant("tsc", ytr, atr, x[tr]),
              "TS-C without memberships": lambda: fit_variant("anchor", ytr, atr, x[tr]),
              "TS constant consequents": lambda: fit_variant_ts(ytr, atr, x[tr]),
              "R-learner splines": lambda: rlearner_splines(ytr, atr, x[tr], gtr)}
    out = []
    for name, mk in models.items():
        try: ghat = mk()(x[ev])
        except Exception as ex: ghat = np.full(ev.sum(), np.nan)
        out.append((name, ghat))
    lr = LinearRegression().fit(np.column_stack([A[tr], XI[tr]]), V[tr]); out.append(("GLM", np.full(ev.sum(), lr.coef_[0])))
    if with_cf:
        try:
            from econml.dml import CausalForestDML
            from sklearn.ensemble import ExtraTreesRegressor
            cf = CausalForestDML(model_y=ExtraTreesRegressor(160, min_samples_leaf=5, random_state=rep), model_t=ExtraTreesRegressor(160, min_samples_leaf=5, random_state=rep+1),
                                 n_estimators=400, min_samples_leaf=5, min_samples_split=10, max_samples=0.45, honest=True, cv=5, random_state=rep)
            cf.fit(V[tr], A[tr], X=x[tr], groups=gtr); out.append(("CF-DML", np.asarray(cf.effect(x[ev]), float).reshape(-1)))
        except Exception as ex: out.append(("CF-DML", np.full(ev.sum(), np.nan)))
    Vo, Ao = V[ev] - EV[ev], A[ev] - EA[ev]; rows = []
    for name, gh in out:
        ok = np.isfinite(gh).all()
        rho = stats.spearmanr(gh, target[ev]).statistic if ok and np.std(gh) > 0 else (0.0 if ok else np.nan)
        rows.append({"condition": cond, "replicate": rep, "model": name,
                     "rmse": float(np.sqrt(np.mean((gh - target[ev])**2))) if ok else np.nan, "spearman": rho,
                     "rloss": float(np.mean((Vo - Ao*gh)**2)) if ok else np.nan,
                     "avg_bias": float(np.mean(gh) - np.mean(target[ev])) if ok else np.nan})
    return rows
