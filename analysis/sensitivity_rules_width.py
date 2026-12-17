"""Sensitivity of the fuzzy increment to the number of rules R and the membership width h (Supplementary Table S13).

Executed after tscfss_setup.py, the library part of mi_boot.py, the generator part of bench_b2.py
(up to `def rlearner_splines`) and fuzzy_increment_1df.py (for the direct solver fit_rh), as in
fuzzy_increment_1df.py. PART selects `benchmark` (semi-synthetic data) or `observed` (imputed data sets).
Writes sensitivity_R_h_benchmark.csv, sensitivity_R_h_audit.csv and sensitivity_R_h_observed.csv to RES.
"""
import os, time, pathlib
import numpy as np, pandas as pd
from scipy import stats

RES = pathlib.Path(os.environ.get("TSC_RES", "results")); RES.mkdir(parents=True, exist_ok=True)
PART = os.environ.get("PART", "all")
CFG = [(8, 1.0), (8, 1.5), (8, 2.5), (16, 1.0), (16, 1.5), (16, 2.5)]
t0 = time.time()

if PART in ("all", "benchmark"):
    rows = []
    for cond in COND:
        for rep in range(1, 26):
            rng = np.random.default_rng([20261216, COND.index(cond), rep]); A, V, target, EV, EA = generate(cond, rng); tr, ev = partition(cond, rng)
            nu = eng._f29_c10l_shared_nuisance_with_splits(y=V[tr], a=A[tr], x=x[tr], groups=grp_[tr], seed=seed + rep)
            ytr, atr = np.asarray(nu["y_tilde"]), np.asarray(nu["a_tilde"])
            for R, h in CFG:
                for kind in ["omega", "anchor"]:
                    gh = fit_rh(ytr, atr, x[tr], R, h, kind)(x[ev])
                    rows.append({"condition": cond, "replicate": rep, "R": R, "h": h, "model": kind,
                                 "rmse": float(np.sqrt(np.mean((gh - target[ev]) ** 2))), "spearman": float(stats.spearmanr(gh, target[ev]).statistic)})
                try:   # would the engine's numerical audit accept this configuration?
                    fit_variant("tsc", ytr, atr, x[tr], R=R, h=h); ok = True
                except Exception:
                    ok = False
                rows.append({"condition": cond, "replicate": rep, "R": R, "h": h, "model": "engine_audit_pass", "rmse": float(ok), "spearman": np.nan})
        print(cond, round(time.time() - t0), "s", flush=True)
    S = pd.DataFrame(rows)
    P = S[S.model != "engine_audit_pass"].pivot_table(index=["condition", "replicate", "R", "h"], columns="model", values="rmse").reset_index()
    P["d"] = P.omega - P.anchor
    summ = P.groupby(["condition", "R", "h"]).agg(omega=("omega", "mean"), anchor=("anchor", "mean"), d=("d", "mean"), sd=("d", "std"), n=("d", "size")).reset_index()
    tq = stats.t.ppf(.975, summ.n - 1) * summ.sd / np.sqrt(summ.n); summ["lo"] = summ.d - tq; summ["hi"] = summ.d + tq
    summ.to_csv(RES / "sensitivity_R_h_benchmark.csv", index=False)
    S[S.model == "engine_audit_pass"].groupby(["R", "h"]).rmse.mean().rename("audit_pass_rate").to_csv(RES / "sensitivity_R_h_audit.csv")

if PART in ("all", "observed"):
    rng = np.random.default_rng(20261215); rows = []
    S_ = np.unique(grp_); r_ = np.random.default_rng(7); s_ = S_.copy(); r_.shuffle(s_)
    fo = {v: i % 5 for i, v in enumerate(s_)}; folds = np.array([fo[v] for v in grp_])
    datasets = [(k, np.log1p(impute(Y, x, a, cen, U, rng))) for k in range(20)] + [("at_limit", np.log1p(np.where(cen, LIM, Y)))]
    for k, Zk in datasets:
        nu = eng._f29_c10l_shared_nuisance_with_splits(y=Zk, a=a, x=x, groups=grp_, seed=seed)
        ytk, atk = np.asarray(nu["y_tilde"]), np.asarray(nu["a_tilde"]); null = np.mean(ytk ** 2)
        for R, h in CFG:
            for kind in ["omega", "anchor"]:
                g = np.zeros(len(ytk))
                for f in range(5):
                    tr_, te_ = folds != f, folds == f
                    g[te_] = fit_rh(ytk[tr_], atk[tr_], x[tr_], R, h, kind)(x[te_])
                rows.append({"data": k, "R": R, "h": h, "model": kind, "rloss_rel_null_pct": 100 * (np.mean((ytk - g * atk) ** 2) / null - 1)})
    pd.DataFrame(rows).to_csv(RES / "sensitivity_R_h_observed.csv", index=False); print("observed", round(time.time() - t0), "s", flush=True)
