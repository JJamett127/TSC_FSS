"""Evaluation on simulated data (main Table 3): 7 conditions x 25 replicates on the 528 development profiles.

Usage: python run_benchmark_b2.py   (needs the development data; see README)
"""
import pathlib, sys
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
exec(open(HERE / "tscfss_setup.py").read())
exec(open(HERE / "bench_b2.py").read())
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 25
rows = []
for cond in COND:
    for rep in range(1, reps + 1):
        rows += run_rep(cond, rep, with_cf=True)
pd.DataFrame(rows).to_csv(OUTROOT / "benchmark_B2_replicates.csv", index=False)
print("saved", OUTROOT / "benchmark_B2_replicates.csv")
