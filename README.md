# TSC_FSS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25306410.svg)](https://doi.org/10.5281/zenodo.25306410)

Archived in Zenodo: version 1.1.0, https://doi.org/10.5281/zenodo.25331660 (version 1.0.0: https://doi.org/10.5281/zenodo.25306411) (all versions: https://doi.org/10.5281/zenodo.25306410).

Code and aggregated results for the article

> **A causal model based on Takagi–Sugeno fuzzy rules for heterogeneous exposure effects, applied to drinking water nitrate**
> J. Jamett Rojas, P. Meléndez Rojas, X. Collao Ferrada, Á. Jeria Madariaga, V. Montenegro Quiroga, O. Vidal Amaya, A. Veloz Baeza.
> Submitted to *Fuzzy Sets and Systems*.

TS-C (Takagi–Sugeno Causal) estimates profile-specific exposure slopes as membership-weighted local consequents fitted to cross-fitted residuals, with memberships that depend on the covariate profile and not on the exposure level.

## Contents

```
engine/                      TS-C estimation engine, as used in the article (unchanged)
  F29_220826_C11K_ENGINE_085AFAC5.py   nuisance cross-fitting, fitting and audit of the hierarchical consequents
  model_dir/                           F23/F25/F20 modules and the core fuzzy model (tsc_auto_agua_core_v1_2_0.py)
analysis/
  tscfss_setup.py            loads the engine and the development data; fitting helpers (TS-C and its ablations)
  bench_b2.py                semi-synthetic generator (Eqs. 15-17) and one replicate of benchmark B2
  run_benchmark_b2.py        benchmark B2, 7 conditions x 25 replicates (Table 2, Fig. 2)
  rbf_compare.py             normalized memberships vs unnormalized Gaussian bumps
  run_equivalent_basis.py    memberships vs equally sized spline / polynomial bases (Supplementary Table S8)
  split_wald.py              split-sample TS-C and test of the fuzzy increment (Proposition 1), wild cluster restricted bootstrap
  mi_boot.py                 multiple imputation of left-censored nitrate, point estimates and system-cluster bootstrap (Table 4, Fig. 4)
  mi_boot_cong.py            same, with exposure-covariate interactions in the imputation model (sensitivity)
  mi_blp.py                  adapted BLP/GATES tests on each imputed data set (Table 3)
  plasmode_blp_mi.py         plasmode size and power of the BLP/GATES tests (Table 3)
  fuzzy_increment_1df.py     directional one-degree-of-freedom test of the fuzzy increment, CR2 variance (Supplementary Table S11)
  sensitivity_application.py exposure support, random-intercept imputation, spatial bootstrap (Supplementary Section S9, Table S12)
  sensitivity_rules_width.py sensitivity of the fuzzy increment to R and h (Supplementary Table S13)
results/                     aggregated outputs reported in the article (CSV)
data/                        synthetic data set with the structure of the real one (no real measurements)
```

## Data

The nitrate measurements are drinking-water surveillance records of the Regional Ministerial Secretariat of Health (SEREMI de Salud) of Valparaíso, Chile. They are administrative data and are **not included** in this repository; they can be requested from that authority. Precipitation (CHIRPS v3.0) and the directory of rural water systems (GEOMOP, Ministry of Public Works) are public.

To run the analyses, place the development matrix, the source panel and the profile grid under `TSC_MODEL_DIR` at the relative paths given in the engine bindings (`F29_C11G_MODEL_BINDINGS["P1_PRECIP_NITRATOS"]["matrix_relative_path"]`, `PRE_TSC_AGUA_090726_OUT/data/paneles_causales_m6_finales/m6_p1_precip_nitratos_final.csv`, and `tsc_rules_profiles.csv`). The engine checks the file hash of the matrix before fitting.

The files in `results/` contain only aggregated quantities (errors, test statistics, p-values, summaries over profiles); they contain no system identifiers or individual measurements.

## Running on the synthetic data

```bash
export TSC_SYNTHETIC=data/synthetic_development_data.csv
python analysis/run_equivalent_basis.py 1
python analysis/mi_boot.py point
```

The synthetic data exercise the full pipeline but do not reproduce the article's numbers (see `data/README.md`).

## Running on the real data

```bash
export TSC_MODEL_DIR=/path/to/model_dir_with_data   # default: engine/model_dir
export TSC_OUT=outputs                               # default: outputs/
python analysis/run_equivalent_basis.py              # Supplementary Table S8
python analysis/run_benchmark_b2.py                  # Table 2
python analysis/mi_boot.py point                     # Table 4, point estimates (20 imputations)
python analysis/mi_boot.py boot 0 999                # Table 4, bootstrap intervals
IMP=0 python analysis/mi_blp.py                      # BLP/GATES on imputed data set 0
```

`split_wald.py` defines the functions of the fuzzy-increment test and is executed after `tscfss_setup.py`. `fuzzy_increment_1df.py` and `sensitivity_application.py` are executed in the same way, after the library part of `mi_boot.py`; `sensitivity_application.py` selects its analysis with `MODE` (`positivity`, `mixed`, `spatial`) and the number of bootstrap replicates with `B`. `sensitivity_rules_width.py` (Supplementary Table S13) is executed after `fuzzy_increment_1df.py`, whose direct solver `fit_rh` it uses.

Software used for the article: Python 3.13, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, scikit-learn 1.6.1, EconML 0.16.0 (causal forest comparator). Results depend on the scikit-learn version through the Extra Trees nuisance models.

## Reproducibility check

Running `run_equivalent_basis.py` on the development data reproduces `results/benchmark_B2_equivalent_basis.csv` and `results/benchmark_B2_rbf.csv` exactly.

## Contact

Jaime Jamett Rojas, Universidad de Valparaíso — jaime.jamett@uv.cl

## License

Code: MIT License (see LICENSE). The license does not cover the surveillance data, which are not distributed.
