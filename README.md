# TSC_FSS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25306410.svg)](https://doi.org/10.5281/zenodo.25306410)

Archived in Zenodo; the DOI above leads to the latest version. Previous versions: 1.1.0 (https://doi.org/10.5281/zenodo.25331660) and 1.0.0 (https://doi.org/10.5281/zenodo.25306411).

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
  bench_b2.py                generator of the simulated data and one replicate of the evaluation
  describe_simulated.py      descriptive statistics of the simulated data (Section 3.1 and Table 3)
  run_benchmark_b2.py        evaluation on simulated data, 7 conditions x 25 replicates (Table 3; Tables S12 and S13)
  rbf_compare.py             normalized memberships vs unnormalized Gaussian bumps
  run_equivalent_basis.py    memberships vs spline and polynomial bases of equal size (Table S5)
  form_penalty.py            form of the consequents and penalty on the rules (Table S11)
  mi_boot.py                 multiple imputation of left-censored nitrate and point estimates; functions used by other scripts
  bootstrap_systems.py       system-cluster bootstrap and sensitivity analyses (Table 5; Tables S6 and S9)
  fuzzy_structure.py         slopes, memberships, and rules in the 20 imputed data sets (Section 3.3)
  mi_blp.py                  adapted BLP/GATES tests on each imputed data set (Table 4)
  plasmode_blp_mi.py         plasmode size and power of the BLP/GATES tests (Table 4)
  split_wald.py              test of the fuzzy increment (Proposition 1), wild cluster restricted bootstrap (Table S4)
  fuzzy_increment_1df.py     directional test of the fuzzy increment, CR2 variance (Table S8)
  exposure_support.py        exposure support (Section S9)
  sensitivity_rules_width.py sensitivity of the fuzzy increment to R and h (Table S10)
results/                     aggregated outputs reported in the article (CSV)
data/                        synthetic data set with the structure of the real one (no real measurements)
```

Tables with an S are in the supplementary material. The estimates of individual water systems (Table S7 and the maps) are not included.

## Data

The nitrate measurements are drinking-water surveillance records of the Regional Ministerial Secretariat of Health (SEREMI de Salud) of Valparaíso, Chile. They are administrative data and are **not included** in this repository; they can be requested from that authority. Rainfall (CHIRPS v3.0) and the directory of rural water systems (GEOMOP, Ministry of Public Works) are public.

To run the analyses, place the development matrix, the source panel and the profile grid under `TSC_MODEL_DIR` at the relative paths given in the engine bindings (`F29_C11G_MODEL_BINDINGS["P1_PRECIP_NITRATOS"]["matrix_relative_path"]`, `PRE_TSC_AGUA_090726_OUT/data/paneles_causales_m6_finales/m6_p1_precip_nitratos_final.csv`, and `tsc_rules_profiles.csv`, or the file named in `TSC_PROFILES`). The engine checks the file hash of the matrix before fitting.

The files in `results/` contain only aggregated quantities (errors, test statistics, p-values, summaries over profiles); they contain no system identifiers or individual measurements.

## Running on the synthetic data

```bash
export TSC_SYNTHETIC=data/synthetic_development_data.csv
python analysis/run_equivalent_basis.py 1
python analysis/mi_boot.py point
python analysis/bootstrap_systems.py point primary
python analysis/bootstrap_systems.py boot primary 0 20
python analysis/bootstrap_systems.py summary
```

The synthetic data exercise the full pipeline but do not reproduce the article's numbers (see `data/README.md`).

## Running on the real data

```bash
export TSC_MODEL_DIR=/path/to/model_dir_with_data   # default: engine/model_dir
export TSC_OUT=outputs                               # default: outputs/
python analysis/run_benchmark_b2.py                  # Table 3
python analysis/run_equivalent_basis.py              # Table S5
python analysis/bootstrap_systems.py point primary   # Table 5, point estimates (20 imputations)
python analysis/bootstrap_systems.py boot primary 0 2000   # Table 5, intervals (can be split into blocks)
python analysis/bootstrap_systems.py summary         # reads all the variants that were run
python analysis/form_penalty.py nitrate              # Table S11, nitrate records
IMP=0 python analysis/mi_blp.py                      # BLP/GATES on imputed data set 0
```

`split_wald.py` defines the functions of the fuzzy-increment test and is executed after `tscfss_setup.py`. `fuzzy_increment_1df.py` is executed in the same way, after the library part of `mi_boot.py`, and `sensitivity_rules_width.py` after `fuzzy_increment_1df.py`, whose direct solver `fit_rh` it uses.

Software used for the article: Python 3.13, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, scikit-learn 1.6.1, EconML 0.16.0 (causal forest comparator); see `requirements.txt`. The earlier benchmark (Table S2) and the prediction of 2025 (Table S1) were run with Python 3.13, NumPy 2.4.6, scikit-learn 1.6.1, and EconML 0.16.0; only their aggregated results are included. Results depend on the scikit-learn version through the Extra Trees nuisance models.

## Reproducibility check

Running `run_equivalent_basis.py` on the development data reproduces `results/benchmark_B2_equivalent_basis.csv` and `results/benchmark_B2_rbf.csv` exactly.

Each bootstrap replicate has its own seed. Replicates run on different computers differ slightly (up to 0.3 mg/L in single profiles and 0.001 mg/L in the mean contrast, in the four replicates compared), because of numerical differences in the linear algebra libraries.

## Changes

**1.2.0**
- Bootstrap corrected: the copies of a system drawn more than once now stay in the same cross-fitting fold. Before, each copy counted as a different system, and a model could be evaluated on a system that it had been fitted to. Replicates increased from 999 to 2,000.
- System recovered: one system had been left out of the reference profiles by a rounding difference in the last decimal. The profiles are now 1,824 from 152 systems (before, 1,812 from 151).
- `bootstrap_systems.py` replaces the bootstrap of `mi_boot.py`, `mi_boot_cong.py`, and part of `sensitivity_application.py`; the rest of the latter is now `exposure_support.py`.
- New: `form_penalty.py`, `fuzzy_structure.py`, `describe_simulated.py`, `requirements.txt`, and the aggregated results of the 2025 prediction and of the earlier benchmark.
- The estimation engine did not change.

## Contact

Jaime Jamett Rojas, Universidad de Valparaíso — jaime.jamett@uv.cl

## License

Code: MIT License (see LICENSE). The license does not cover the surveillance data, which are not distributed.
