"""Exposure support (Supplementary Section S9): how much of the rainfall is explained by the covariates, how much
residual variation lies between systems, and the support of the scenario levels in each reference profile.

Usage: python exposure_support.py
"""
import sys, os, pathlib, numpy as np, pandas as pd
sys.argv = ["mi_boot.py", "lib"]
exec(open(pathlib.Path(__file__).with_name("mi_boot.py")).read())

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
