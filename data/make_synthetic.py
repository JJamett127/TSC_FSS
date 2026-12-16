"""How data/synthetic_development_data.csv was generated (requires the real development data; kept for transparency).

Plasmode-type generator: the TS-C model and the Extra Trees nuisances fitted on the real data define
Z* = q(X*) + gamma(X*) {A* - m(X*)} + e*, with
  X*  real time structure (year, month) and system covariates perturbed per system
      (longitude and latitude + N(0, 0.10 deg), log connections + N(0, 0.30)), systems renamed at random;
  A*  = max(0, m(X*) + permuted cross-fitted exposure residuals);
  e*  permuted cross-fitted outcome residuals;
  Y*  = max(0, exp(Z*) - 1), left-censored below 12 mg/L in rows whose real value was reported "<12"
      and below 3.4 mg/L otherwise.
No real nitrate value, date or system identifier is contained in the synthetic file.
"""
import pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
__file__ = str(HERE.parent / "analysis" / "make_synthetic.py")
exec(open(HERE.parent / "analysis" / "tscfss_setup.py").read())   # real data (not distributed)
src = open(HERE.parent / "analysis" / "mi_boot.py").read(); exec(src[:src.find("prof =")].split("exec(open", 1)[0])
exec(src[src.find("# censoring flags"):src.find("cen12 =")])
rs = np.random.default_rng(20261216)
fz_all, ft_all = fit(np.arange(len(y)))
LEAF = max(3, min(10, len(y) // 25))
q_mod = eng._f29_c10l_extra_trees(seed=seed + 101, min_samples_leaf=LEAF).fit(x, y)
m_mod = eng._f29_c10l_extra_trees(seed=seed + 202, min_samples_leaf=LEAF).fit(x, a)
eps = yt - gamma(fz_all, ft_all, x) * at
sysu = dev.drop_duplicates("ID_SSR")[["ID_SSR", "m6_static_lon", "m6_static_lat", "m6_static_log_arr"]].reset_index(drop=True)
syn_sys = pd.DataFrame({"ID_SSR": sysu.ID_SSR, "lon": sysu.m6_static_lon + rs.normal(0, 0.10, len(sysu)),
                        "lat": sysu.m6_static_lat + rs.normal(0, 0.10, len(sysu)), "log_arr": sysu.m6_static_log_arr + rs.normal(0, 0.30, len(sysu))})
syn_sys["system"] = [f"S{p + 1:03d}" for p in rs.permutation(len(sysu))]
X = dev[["ID_SSR", "m6_time_year_centered", "m6_time_month_sin", "m6_time_month_cos", "sample_date"]].merge(syn_sys, on="ID_SSR", how="left")
xs = np.column_stack([X.m6_time_year_centered, X.m6_time_month_sin, X.m6_time_month_cos, X.lon, X.lat, X.log_arr]).astype(float)
mh, qh, gs = m_mod.predict(xs), q_mod.predict(xs), gamma(fz_all, ft_all, xs)
A_s = np.clip(mh + rs.permutation(at), 0, None)
Y_s = np.clip(np.expm1(qh + gs * (A_s - mh) + rs.permutation(eps)), 0, None)
L = np.where(np.asarray(flag) == "<12", 12.0, 3.4); cen = Y_s < L
d = pd.to_datetime(X.sample_date)
syn = pd.DataFrame({"system": X.system, "year": d.dt.year, "month": d.dt.month,
                    "nitrate_mg_L_NO3": np.where(cen, np.nan, Y_s.round(2)), "censored": cen, "censoring_limit_mg_L": np.where(cen, L, np.nan),
                    "precip_365d_mm": A_s.round(1), "lon": X.lon.round(4), "lat": X.lat.round(4), "log_connections": X.log_arr.round(3)})
syn.sort_values(["system", "year", "month"]).to_csv(HERE / "synthetic_development_data.csv", index=False)
