"""Load the TS-C engine and the development data, and define the fitting helpers.

Executed (not imported) at the top of each analysis script:
    exec(open(pathlib.Path(__file__).with_name("tscfss_setup.py")).read())

Environment variables
    TSC_MODEL_DIR    folder with the F23/F25/F20 modules and the core module (default: engine/model_dir)
    TSC_ENGINE_FILE  the F29 engine module (default: engine/F29_220826_C11K_ENGINE_085AFAC5.py)
    TSC_OUT          folder for outputs (default: outputs/)
The development matrix and the source panel are surveillance data of the Regional Ministerial
Secretariat of Health of Valparaiso and are not distributed; they must be placed under TSC_MODEL_DIR
at the relative paths given in the engine bindings (see README).
"""
import sys, time, importlib.util, pathlib, os
import numpy as np, pandas as pd, sklearn

REPO = pathlib.Path(__file__).resolve().parents[1] if "__file__" in globals() else pathlib.Path.cwd()
ROOT = pathlib.Path(os.environ.get("TSC_MODEL_DIR", REPO / "engine" / "model_dir"))
ENG = pathlib.Path(os.environ.get("TSC_ENGINE_FILE", REPO / "engine" / "F29_220826_C11K_ENGINE_085AFAC5.py"))
OUTROOT = pathlib.Path(os.environ.get("TSC_OUT", REPO / "outputs")); OUTROOT.mkdir(parents=True, exist_ok=True)
print("sklearn", sklearn.__version__)

spec = importlib.util.spec_from_file_location("f29c11k", ENG); eng = importlib.util.module_from_spec(spec)
sys.modules["f29c11k"] = eng; spec.loader.exec_module(eng)
outcome = "P1_PRECIP_NITRATOS"; binding = eng.F29_C11G_MODEL_BINDINGS[outcome]
SYN = os.environ.get("TSC_SYNTHETIC")   # path to data/synthetic_development_data.csv to run without the real data
if SYN:
    _s = pd.read_csv(SYN)
    dev = pd.DataFrame({"ID_SSR": _s["system"], "A_factual": _s["precip_365d_mm"],
                        "Y_observed": np.log1p(np.where(_s["censored"], _s["censoring_limit_mg_L"], _s["nitrate_mg_L_NO3"])),
                        "m6_time_year_centered": _s["year"] - 2023,
                        "m6_time_month_sin": np.sin(2 * np.pi * _s["month"] / 12), "m6_time_month_cos": np.cos(2 * np.pi * _s["month"] / 12),
                        "m6_static_lon": _s["lon"], "m6_static_lat": _s["lat"], "m6_static_log_arr": _s["log_connections"]})
    print("SYNTHETIC DATA:", SYN)
else:
    mat = eng._f29_c10n_materialize_one_matrix(matrix_path=ROOT / binding["matrix_relative_path"], outcome_id=outcome,
                                               expected=eng.F29_C10M_OUTER_2025[outcome], verify_file_hash=True)
    dev = mat.pop("dataframe")
feat = list(eng.F29_C11G_FEATURE_ORDER)
x = dev.loc[:, feat].to_numpy(float); a = dev["A_factual"].to_numpy(float); y = dev["Y_observed"].to_numpy(float)
grp = dev["ID_SSR"].astype(str).to_numpy(); grp_ = grp
seed = int(eng._f29_c10s_seed(outcome))
P = {"f25": ROOT / "F25_TSC_AGUA_v1_0_1.py",
     "f20": ROOT / "IMPLEMENTAR_ABLACION_REPARACIONES_FUZZY_CAUSALES_JERARQUICAS_OFFSET_MODERADORES_TSC_AGUA_V2_S3_0F20_v1_0_0.py",
     "core": ROOT / "PRE_TSC_AGUA_090726_OUT/comparacion_outcomes_potenciales_v1/protocol/v2_s3_0f_agua_attenuation_repair_v1_0_0/implementation/tsc_auto_agua_core_v1_2_0.py"}
f25 = eng._f29_c10l_import_module(P["f25"], "f29_c10l_f25_sealed"); f23 = f25.configure_f23(ROOT.resolve())
f20 = eng._f29_c10l_import_module(P["f20"], "f29_c10l_f20_sealed"); f23._BASE = f20; f23.patch_base(f20)
core = eng._f29_c10l_import_module(P["core"], "f29_c10l_core_sealed")
nuis = eng._f29_c10l_shared_nuisance_with_splits(y=y, a=a, x=x, groups=grp, seed=seed)
yt, at = np.asarray(nuis["y_tilde"]), np.asarray(nuis["a_tilde"])
R0, K0, H0, RIDGE = int(binding["selected_rule_count"]), int(binding["antecedent_features"]), float(binding["width_scale"]), float(binding["ridge"])
print("n", len(y), "systems", len(np.unique(grp)), "binding", R0, K0, H0, RIDGE)
KQ, LB = eng.F29_C04B_KNOT_QUANTILE, eng.F29_C04B_LOCAL_BASIS
MA, MO, MM = eng.F29_C04B_ANCHOR_MULTIPLIER, eng.F29_C04B_OFFSET_MULTIPLIER, eng.F29_C04B_MODERATOR_MULTIPLIER


def fit(idx):
    fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0, K0, H0, RIDGE), seed + 1000).fit_residualized(yt[idx], at[idx], x[idx])
    ft = eng._f29_c04b_fit_local4_engine(f23_module=f23, fuzzy=fz, y_tilde=yt[idx], a_tilde=at[idx], x_train=x[idx], ess_adaptive=False)
    return fz, ft


def gamma(fz, ft, xq):
    return np.asarray(eng._f29_c04b_predict_and_audit(fitted=ft, fuzzy=fz, x_validation=xq)["prediction"], float).reshape(-1)


def oof_gamma(split_seed):
    rng = np.random.default_rng(split_seed); s = np.unique(grp); rng.shuffle(s)
    fo = {v: i % 5 for i, v in enumerate(s)}; folds = np.array([fo[v] for v in grp]); g = np.full(len(y), np.nan)
    for k in range(5):
        fz, ft = fit(np.flatnonzero(folds != k)); g[folds == k] = gamma(fz, ft, x[folds == k])
    return g


def fit_variant(v, ytr, atr, xtr, R=R0, h=H0):
    """Learners of the ablation: null, constant slope, TS-C, TS-C without memberships, constant consequents."""
    if v == "null": return lambda xq: np.zeros(len(xq))
    if v == "constant":
        b = float(np.sum(atr * ytr) / np.sum(atr ** 2)); return lambda xq: np.full(len(xq), b)
    fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R, K0, h, RIDGE), seed + 1000).fit_residualized(ytr, atr, xtr)
    if v == "tsc":
        ft = eng._f29_c04b_fit_local4_engine(f23_module=f23, fuzzy=fz, y_tilde=ytr, a_tilde=atr, x_train=xtr, ess_adaptive=False)
        return lambda xq: gamma(fz, ft, xq)
    if v == "anchor":   # same H(x) and anchor penalty, no membership terms
        prep = f23.prepare_subspace(fz, xtr, atr, KQ, LB, False)
        m = f23.fit_matched_anchor(ytr, atr, xtr, prep, "FOUR_GROUP_RIDGE", MA, MO, MM)
        return lambda xq: np.asarray(m.predict(xq), float).reshape(-1)
    if v == "ts_const":  # standard TS with constant rule consequents
        return lambda xq: np.asarray(fz.predict(xq) if hasattr(fz, "predict") else fz.effect(xq), float).reshape(-1)
    raise ValueError(v)


def fit_variant_ts(ytr, atr, xtr):
    fz = core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0, K0, H0, RIDGE), seed + 1000).fit_residualized(ytr, atr, xtr)
    return lambda xq: np.asarray(fz.predict_effect(xq), float).reshape(-1)
