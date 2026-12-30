"""Structure of the fuzzy component in the 20 imputed data sets (main Section 3.3): slopes, memberships, and rules.

Usage: python fuzzy_structure.py
"""
import sys, pathlib, numpy as np, pandas as pd
sys.argv = ["mi_boot.py", "lib"]
exec(open(pathlib.Path(__file__).with_name("mi_boot.py")).read())
rng = np.random.default_rng(20261215); s = prof["ID_SSR"].to_numpy(); rows = []
for k in range(20):
    yy = np.log1p(impute(Y, x, a, cen, U, rng))
    nu = eng._f29_c10l_shared_nuisance_with_splits(y=yy, a=a, x=x, groups=grp_, seed=seed); yv, av = np.asarray(nu["y_tilde"]), np.asarray(nu["a_tilde"])
    fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0, K0, H0, RIDGE), seed + 1000).fit_residualized(yv, av, x)
    ft = eng._f29_c04b_fit_local4_engine(f23_module=f23, fuzzy=fz, y_tilde=yv, a_tilde=av, x_train=x, ess_adaptive=False)
    p = eng._f29_c04b_predict_and_audit(fitted=ft, fuzzy=fz, x_validation=xref)
    g = np.asarray(p["prediction"], float).reshape(-1) * 100; L = np.asarray(p["local_effects"], float) * 100; W = np.asarray(fz.weights(xref), float)
    gs = pd.Series(g).groupby(s).transform("mean").to_numpy(); med = np.median(L, 0); mass = W.mean(0)
    rows.append({"imp": k, "antecedents": "|".join(str(int(j)) for j in fz.selected_features_), "g_min100": g.min(), "g_max100": g.max(), "g_sd100": g.std(),
                 "maxw_median": np.median(W.max(1)), "maxw_gt05": (W.max(1) > 0.5).mean(), "mass_min": mass.min(), "mass_max": mass.max(),
                 "rule_med_min100": med.min(), "rule_med_max100": med.max(), "between_share": ((gs - g.mean()) ** 2).sum() / ((g - g.mean()) ** 2).sum()})
d = pd.DataFrame(rows); d.to_csv(OUTROOT / "fuzzy_structure_imputed.csv", index=False)
print(d.drop(columns="antecedents").describe().loc[["min", "50%", "mean", "max"]].T.round(4).to_string())
