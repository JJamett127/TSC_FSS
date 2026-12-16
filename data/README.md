# Synthetic data

`synthetic_development_data.csv` (528 rows, 145 systems) has the structure of the development data of the article but **contains no real measurement**. It lets the analysis code run end to end; its results will not reproduce the numbers of the article.

| Column | Meaning |
|---|---|
| system | synthetic system label (S001...), not related to any real system code |
| year, month | sampling year and month (the model uses only these) |
| nitrate_mg_L_NO3 | synthetic nitrate, mg/L as NO3-; empty when censored |
| censored, censoring_limit_mg_L | left-censoring indicator and limit (12 or 3.4 mg/L) |
| precip_365d_mm | synthetic 365-day antecedent precipitation (mm) |
| lon, lat, log_connections | perturbed system covariates (degrees; log of service connections) |

`synthetic_profile_grid.csv` crosses each synthetic system with the 12 reference months of 2023 (counterfactual profiles).
`make_synthetic.py` documents the generator; it needs the real data, which are not distributed.

Use: `export TSC_SYNTHETIC=data/synthetic_development_data.csv` before running the scripts in `analysis/`.
