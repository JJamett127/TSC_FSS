import json, os, pathlib, time, sys
import numpy as np, pandas as pd
from scipy import optimize, stats

exec(open(pathlib.Path(__file__).with_name("tscfss_setup.py")).read())
OUT = OUTROOT / "mi_boot_cong"; OUT.mkdir(parents=True, exist_ok=True)
grp_ = groups if "groups" in globals() else grp

# censoring flags from the source panel (or from the synthetic data set)
if SYN:
    flag = pd.Series(np.where(_s["censored"] & (_s["censoring_limit_mg_L"] == 12), "<12", np.where(_s["censored"], "<3,4", "m")))
else:
    P = ROOT / "PRE_TSC_AGUA_090726_OUT/data/paneles_causales_m6_finales/m6_p1_precip_nitratos_final.csv"  # not distributed
    src = pd.read_csv(P, low_memory=False)
    src["date"] = pd.to_datetime(src["fecha_muestra_iso"], errors="coerce").dt.date.astype(str)
    src["Y"] = pd.to_numeric(src["valor"], errors="coerce").round(4)
    dv = dev[["m1_row_id", "ID_SSR", "sample_date", "Y_observed"]].copy()
    dv["date"] = pd.to_datetime(dv["sample_date"], errors="coerce").dt.date.astype(str)
    dv["Y"] = np.expm1(dv["Y_observed"]).round(4)
    m = dv.merge(src[["ID_SSR", "date", "Y", "valor_original"]], on=["ID_SSR", "date", "Y"], how="left")
    m["vo"] = m["valor_original"].astype(str)
    flag = m.groupby("m1_row_id")["vo"].agg(lambda s: "<12" if (s == "<12").any() else ("<3,4" if (s == "<3,4").any() else "m")).reindex(dev.m1_row_id)
cen12 = (flag == "<12").to_numpy(); cen34 = (flag == "<3,4").to_numpy(); cen = cen12 | cen34
Y = np.expm1(y); LIM = np.where(cen12, 12.0, np.where(cen34, 3.4, np.nan)); U = np.log1p(LIM)
print("censored", cen12.sum(), cen34.sum(), flush=True)

if SYN:
    _g = pd.read_csv(pathlib.Path(SYN).with_name("synthetic_profile_grid.csv"))
    prof = pd.DataFrame({"ID_SSR": _g["system"], "reference_month": _g["reference_month"], "m6_time_year_centered": 0.0,
                         "m6_time_month_sin": np.sin(2 * np.pi * _g["reference_month"] / 12), "m6_time_month_cos": np.cos(2 * np.pi * _g["reference_month"] / 12),
                         "m6_static_lon": _g["lon"], "m6_static_lat": _g["lat"], "m6_static_log_arr": _g["log_connections"]})
else:  # profile grid of the article, not distributed
    prof = pd.read_csv(os.environ.get("TSC_PROFILES", ROOT / "tsc_rules_profiles.csv")).drop_duplicates(["ID_SSR", "reference_month"]).reset_index(drop=True)
xref = prof[feat].to_numpy(float)
QL = {"Q10": 63.621, "Q50": 120.237, "Q90": 224.234}
LEAF = max(3, min(10, len(y) // 25))

def fit_predict(Yv, xx, aa, gg):
    yy = np.log1p(Yv)
    nu = eng._f29_c10l_shared_nuisance_with_splits(y=yy, a=aa, x=xx, groups=gg, seed=seed)
    ytv, atv = np.asarray(nu["y_tilde"]), np.asarray(nu["a_tilde"])
    fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0, K0, H0, RIDGE), seed + 1000).fit_residualized(ytv, atv, xx)
    ft = eng._f29_c04b_fit_local4_engine(f23_module=f23, fuzzy=fz, y_tilde=ytv, a_tilde=atv, x_train=xx, ess_adaptive=False)
    g = gamma(fz, ft, xref)
    lf = max(3, min(10, len(yy) // 25))
    q = eng._f29_c10l_extra_trees(seed=seed + 101, min_samples_leaf=lf).fit(xx, yy).predict(xref)
    mh = eng._f29_c10l_extra_trees(seed=seed + 202, min_samples_leaf=lf).fit(xx, aa).predict(xref)
    conc = {k: np.expm1(q + g * (v - mh)) for k, v in QL.items()}
    return g, conc

def design(xx, aa):
    xs = (xx - x.mean(0)) / x.std(0); as_ = (aa - a.mean()) / a.std()
    return np.column_stack([np.ones(len(aa)), xs, as_, xs * as_[:, None]])

def fit_censored(Z, Ub, cb, D, start=None):
    def nll(p):
        b, ls = p[:-1], p[-1]; s = np.exp(ls); mu = D @ b
        ll = np.where(cb, stats.norm.logcdf((Ub - mu) / s), stats.norm.logpdf((Z - mu) / s) - ls)
        return -ll.sum()
    p0 = start if start is not None else np.r_[np.linalg.lstsq(D, Z, rcond=None)[0], np.log(Z.std())]
    r = optimize.minimize(nll, p0, method="BFGS")
    return r.x, nll

def num_hess(f, p, h=1e-4):
    k = len(p); H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            e1 = np.zeros(k); e2 = np.zeros(k); e1[i] = h; e2[j] = h
            H[i, j] = H[j, i] = (f(p + e1 + e2) - f(p + e1 - e2) - f(p - e1 + e2) + f(p - e1 - e2)) / (4 * h * h)
    return H

def impute(Yv, xx, aa, cb, Ub, rng, draw_params=True, start=None):
    Z = np.log1p(Yv); D = design(xx, aa)
    p, nll = fit_censored(Z, Ub, cb, D, start)
    if draw_params:
        try:
            cov = np.linalg.inv(num_hess(nll, p)); p = rng.multivariate_normal(p, (cov + cov.T) / 2)
        except Exception:
            pass
    b, s = p[:-1], np.exp(p[-1]); mu = (D @ b)[cb]
    zc = mu + s * stats.truncnorm.rvs((0 - mu) / s, (Ub[cb] - mu) / s, random_state=rng)
    Yk = Yv.copy(); Yk[cb] = np.expm1(zc); return Yk

def summarise(g, conc):
    t = {"Q50vsQ10": conc["Q50"] - conc["Q10"], "Q90vsQ50": conc["Q90"] - conc["Q50"], "Q90vsQ10": conc["Q90"] - conc["Q10"]}
    return g, conc, t

mode = sys.argv[1] if len(sys.argv) > 1 else "point"
rng = np.random.default_rng(20261215)
if mode == "point":
    G, C, T = [], {k: [] for k in QL}, {k: [] for k in ["Q50vsQ10", "Q90vsQ50", "Q90vsQ10"]}
    for k in range(20):
        Yk = impute(Y, x, a, cen, U, rng)
        g, conc, t = summarise(*fit_predict(Yk, x, a, grp_))
        G.append(g); [C[q].append(conc[q]) for q in QL]; [T[c].append(t[c]) for c in T]
    np.savez(OUT / "point.npz", G=np.array(G), **{f"C_{q}": np.array(C[q]) for q in QL}, **{f"T_{c}": np.array(T[c]) for c in T})
    print("point done", flush=True)
elif mode == "boot":
    b0, b1 = int(sys.argv[2]), int(sys.argv[3])
    systems = np.unique(grp_)
    for b in range(b0, b1):
        r = np.random.default_rng([20261215, b])
        draw = r.choice(systems, size=len(systems), replace=True)
        idx = np.concatenate([np.where(grp_ == s)[0] for s in draw])
        lab = np.concatenate([np.repeat(f"{s}_{j}", (grp_ == s).sum()) for j, s in enumerate(draw)])
        try:
            Yk = impute(Y[idx], x[idx], a[idx], cen[idx], U[idx], r)
            g, conc, t = summarise(*fit_predict(Yk, x[idx], a[idx], lab))
        except Exception as e:
            print("fail", b, type(e).__name__, str(e)[:120], flush=True); continue
        np.savez(OUT / f"boot_{b:04d}.npz", g=g, **{f"C_{q}": conc[q] for q in QL}, **{f"T_{c}": t[c] for c in t})
        if b % 25 == 0: print("boot", b, time.strftime("%H:%M:%S"), flush=True)
    print("boot done", b0, b1, flush=True)
