"""Descriptive statistics of the simulated data sets (main Section 3.1 and Table 3): 7 conditions x 25 replicates.

Usage: python describe_simulated.py
"""
import pathlib, numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
exec(open(HERE / "tscfss_setup.py").read())
exec(open(HERE / "bench_b2.py").read())
rows = []
for c in COND:
    for rep in range(1, 26):
        rng = np.random.default_rng([20261216, COND.index(c), rep]); A, V, t, EV, EA = generate(c, rng); tr, ev = partition(c, rng)
        rows.append({"condition": c, "rainfall_mean": A.mean(), "rainfall_sd": A.std(), "outcome_mean": V.mean(), "outcome_sd": V.std(),
                     "correlation": np.corrcoef(A, V)[0, 1], "rainfall_explained_by_covariates": EA.var() / A.var(),
                     "outcome_explained_by_covariates": EV.var() / V.var(), "true_slope_mean": t.mean(), "true_slope_sd": t.std(),
                     "true_slope_negative_share": (t < 0).mean(), "true_slope_sd_evaluation": t[ev].std()})
d = pd.DataFrame(rows).groupby("condition", sort=False).mean(); d.to_csv(OUTROOT / "simulated_data_description.csv"); print(d.round(3).to_string())
