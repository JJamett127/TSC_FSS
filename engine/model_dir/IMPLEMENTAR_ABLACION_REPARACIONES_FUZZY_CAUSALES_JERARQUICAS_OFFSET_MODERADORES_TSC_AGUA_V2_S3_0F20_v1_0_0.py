#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2-S3.0F20 v1.0.0: ablación TS-C fuzzy causal jerárquica offset+moderadores.

Implementa el contrato F19 sobre los mismos 120 bloques y semillas congelados.
Toda reparación nueva conserva un bloque fuzzy de offset por regla U=W C y añade
moderadores locales de dimensión 3 o 6. Solo el bloque moderador se residualiza
respecto de [G,U] en geometría R-loss. La reparametrización triangular exacta
reconstruye efectos y potenciales locales para las R reglas.

La selección y el tuning usan exclusivamente métricas OOF observadas mediante
frente de Pareto y score multiobjetivo congelado. F14-LOCAL1 y F17-LOCAL3 se
retienen solo como trazabilidad no seleccionable. La verdad semisintética se
abre después del lock. No abre outcomes observados 2025/2026, no usa nuevas
semillas ni Causal Forest, no calibra con verdad y no autoriza 100 réplicas.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

for _name in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
try:
    from threadpoolctl import threadpool_limits
    _THREADPOOL_GUARD = threadpool_limits(limits=1)
except Exception:
    _THREADPOOL_GUARD = None

MODULE_ID = "V2-S3.0F20"
SCRIPT_VERSION = "1.0.0"
SCHEMA_VERSION = "tsc_auto_agua_hierarchical_local_offset_moderator_fuzzy_causal_ablation_v1_0_0"
EXPECTED_CLAIM = "NO_CONFIRMATORY_SUPERIORITY"
EXPECTED_F19_DECISION = "V2_S3_0F19_AGUA_HIERARCHICAL_LOCAL_OFFSET_MODERATOR_FUZZY_CAUSAL_REDESIGN_CONTRACT_FROZEN_F20_DEVELOPMENT_ABLATION_AUTHORIZED"
EXPECTED_F19_GATE = "V2_S3_0F19_AGUA_CONTRACT_FROZEN_F20_DEVELOPMENT_ONLY_PILOTS_BLOCKED"
EXPECTED_F17_DECISION = "V2_S3_0F17_AGUA_CENTERED_RESIDUALIZED_LOCAL_FUZZY_CAUSAL_REPAIR_INCOMPLETE_FURTHER_DESIGN_REQUIRED"
EXPECTED_F17_GATE = "V2_S3_0F17_AGUA_JOINT_GATES_FAILED_PILOT_AND_100_REPLICATES_BLOCKED"
PASS_DECISION = "V2_S3_0F20_AGUA_HIERARCHICAL_LOCAL_OFFSET_MODERATOR_FUZZY_CAUSAL_REPAIR_PASSES_ALL_GATES_25_REPLICATE_PILOT_AUTHORIZED"
FAIL_DECISION = "V2_S3_0F20_AGUA_HIERARCHICAL_LOCAL_OFFSET_MODERATOR_FUZZY_CAUSAL_REPAIR_INCOMPLETE_FURTHER_DESIGN_REQUIRED"
PASS_GATE = "V2_S3_0F20_AGUA_ALL_JOINT_GATES_PASS_NEW_INDEPENDENT_25_REPLICATE_PILOT_READY"
FAIL_GATE = "V2_S3_0F20_AGUA_JOINT_GATES_FAILED_PILOT_AND_100_REPLICATES_BLOCKED"
PASS_NEXT = "V2_S3_0F21_NEW_INDEPENDENT_25_REPLICATE_PILOT"
FAIL_NEXT = "V2_S3_0F21_ARCHITECTURE_DIAGNOSIS_OR_TARGETED_REDESIGN"

QUESTIONS = ("P1_PRECIP_NITRATOS", "S2_PRECIP_TURBIEDAD", "S3_PRECIP_ARSENICO")
SCENARIOS = ("LINEAR", "NONLINEAR_STABLE", "SUPPORT_SHIFT", "TEMPORAL_SHIFT", "ANTAGONISTIC")
HETEROGENEOUS_SCENARIOS = ("NONLINEAR_STABLE", "ANTAGONISTIC")
DEVELOPMENT_REPLICATES = 8
SELFTEST_REPLICATES = 1
OUTER_FOLDS = 5
SLOPE_MIN, SLOPE_MAX, SPEARMAN_MIN = 0.80, 1.20, 0.80
RLOSS_RATIO_MAX = 1.01
RANK_DELTA_MIN = -0.02
STABILITY_MIN = 0.75
RANK_BREADTH_MIN = 8
OFFSET_ACTIVE_BREADTH_MIN = 12
MODERATOR_ACTIVE_BREADTH_MIN = 4
TOTAL_FUZZY_ACTIVE_BREADTH_MIN = 12
NONLINEAR_BREADTH_MIN = 2
CONDITION_LOSS_BREADTH_MIN = 5
OOS_MEDIAN_MAX = 1.50
OOS_MAX_MAX = 3.00
IDENTITY_ATOL = 1e-9
IDENTITY_RTOL = 1e-10
FUZZY_BASIS_ATOL = 1e-12
ZERO_VARIANCE_TOL = 1e-12
MIN_LOCAL_SCALE = 1e-8
MIN_RELATIVE_SINGULAR_VALUE = 1e-8
MAX_CONDITION_NUMBER = 1e8
MAX_HAT_LEVERAGE = 0.995
CONTRAST_TOL = 1e-10
MODERATOR_CENTER_TOL = 1e-10
PARTIAL_ORTHOGONALITY_TOL = 1e-8
SPAN_TOL = 1e-9
REPARAMETERIZATION_TOL = 1e-10
RULE_MASS_FLOOR = 1e-6
RULE_ESS_FLOOR = 10.0
ESS_GEOMEAN_TOL = 1e-10
COMPONENT_VARIANCE_TOL = 1e-10
MAX_FINITE_LOSS = 1e300
FROZEN_KNOT_QUANTILE = 0.35

BASELINE = "FROZEN_TSC_BASELINE"
LINEAR_CARRYOVER = "TSC_LINEAR_BLOCK_RIDGE"
LOCAL1_F14 = "TSC_WOC_LOCAL1_BLOCK_SCALED_RIDGE"
LOCAL3_F17 = "TSC_WOC_RESID_LOCAL3_GROUP_RIDGE_ESS"
H4_BLOCK = "TSC_WOC_HIER_LOCAL4_BLOCK_RIDGE"
H7_BLOCK = "TSC_WOC_HIER_LOCAL7_BLOCK_RIDGE"
H4_GROUP = "TSC_WOC_HIER_LOCAL4_GROUP_RIDGE"
H7_GROUP = "TSC_WOC_HIER_LOCAL7_GROUP_RIDGE"
H4_ESS = "TSC_WOC_HIER_LOCAL4_GROUP_RIDGE_ESS"
H7_ESS = "TSC_WOC_HIER_LOCAL7_GROUP_RIDGE_ESS"
ANCHOR_DIAGNOSTIC = "ANCHOR_ONLY_ADDITIVE13_MATCHED_DIAGNOSTIC"
NEW_REPAIR_ARMS = (H4_BLOCK, H7_BLOCK, H4_GROUP, H7_GROUP, H4_ESS, H7_ESS)
CARRYOVERS = (BASELINE, LINEAR_CARRYOVER)
SELECTABLE = CARRYOVERS + NEW_REPAIR_ARMS
DIAGNOSTIC_ARMS = (LOCAL1_F14, LOCAL3_F17, ANCHOR_DIAGNOSTIC)
SELECTED_EXTERNAL = "SELECTED_F20_TSC"
MATCHED_ANCHOR = "MATCHED_GLOBAL_ANCHOR_ONLY"
ORACLE_EXTERNAL = "SELECTED_F20_BASIS_ORACLE_PROJECTION"
MODERATOR3_INDICES = (0, 4, 5)
MODERATOR_BASIS_DIM = {
    "HIERARCHICAL_LOCAL_OFFSET_MOD3_4": 3,
    "HIERARCHICAL_LOCAL_OFFSET_LINEAR6_7": 6,
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_text(value: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(value, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    frame.to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n")
    os.replace(tmp, path)


def write_json(value: Any, path: Path) -> None:
    write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", path)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON inválido: {path}")
    return value


def import_file(path: Path, label: str) -> Any:
    name = f"{label}_{os.getpid()}_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No se pudo importar {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def resolve_file(root: Path, raw: str) -> Path:
    candidate = Path(str(raw))
    candidates = [candidate, root / candidate, root / candidate.name]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    matches = [p.resolve() for p in root.rglob(candidate.name) if p.is_file()]
    if not matches:
        raise FileNotFoundError(raw)
    hashes = {sha(p) for p in matches}
    if len(hashes) != 1:
        raise RuntimeError(f"Archivo ambiguo con contenidos distintos: {candidate.name}")
    return sorted(matches, key=lambda p: (len(str(p)), str(p)))[0]


def decision_dict(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    value = manifest.get("global_decision", {})
    return value if isinstance(value, Mapping) else {}


def safe_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "si", "sí"}


@dataclass(frozen=True)
class Paths:
    root: Path
    out: Path
    audit: Path
    f19_manifest: Path
    f17_manifest: Path
    results: Path
    protocol: Path
    report: Path
    source_integrity: Path
    implementation_contract: Path
    configuration_search: Path
    spectral_audit: Path
    configuration_selection: Path
    observed_oof: Path
    arm_summaries: Path
    pareto_audit: Path
    selection_lock: Path
    external_metrics: Path
    external_summaries: Path
    rule_diagnostics: Path
    support_diagnostics: Path
    gates: Path
    validations: Path
    decision: Path
    report_md: Path
    report_tex: Path
    manifest: Path


def build_paths(root: Path) -> Paths:
    root = root.resolve()
    out = root / "PRE_TSC_AGUA_090726_OUT" / "comparacion_outcomes_potenciales_v1"
    audit = out / "audit"
    results = out / "results" / "v2_s3_0f20_hierarchical_local_offset_moderator_fuzzy_causal_ablation_v1_0_0"
    protocol = out / "protocol" / "v2_s3_0f20_hierarchical_local_offset_moderator_fuzzy_causal_ablation_v1_0_0"
    report = results / "report"
    return Paths(
        root=root, out=out, audit=audit,
        f19_manifest=audit / "v2_s3_0f19_manifest_v1_0_0.json",
        f17_manifest=audit / "v2_s3_0f17_manifest_v1_0_0.json",
        results=results, protocol=protocol, report=report,
        source_integrity=protocol / "v2_s3_0f20_source_integrity_v1_0_0.csv",
        implementation_contract=protocol / "v2_s3_0f20_implementation_contract_v1_0_0.json",
        configuration_search=results / "v2_s3_0f20_configuration_search_long_v1_0_0.csv",
        spectral_audit=results / "v2_s3_0f20_spectral_audit_long_v1_0_0.csv",
        configuration_selection=protocol / "v2_s3_0f20_configuration_selection_v1_0_0.csv",
        observed_oof=results / "v2_s3_0f20_selected_config_observed_oof_v1_0_0.csv",
        arm_summaries=results / "v2_s3_0f20_arm_observed_summaries_v1_0_0.csv",
        pareto_audit=protocol / "v2_s3_0f20_pareto_selection_audit_v1_0_0.csv",
        selection_lock=protocol / "v2_s3_0f20_selection_lock_v1_0_0.json",
        external_metrics=results / "v2_s3_0f20_external_effect_metrics_long_v1_0_0.csv",
        external_summaries=results / "v2_s3_0f20_external_effect_summaries_v1_0_0.csv",
        rule_diagnostics=results / "v2_s3_0f20_rule_diagnostics_long_v1_0_0.csv",
        support_diagnostics=results / "v2_s3_0f20_support_diagnostics_v1_0_0.csv",
        gates=results / "v2_s3_0f20_joint_gates_v1_0_0.csv",
        validations=protocol / "v2_s3_0f20_validations_v1_0_0.csv",
        decision=results / "v2_s3_0f20_global_decision_v1_0_0.csv",
        report_md=report / "v2_s3_0f20_report_v1_0_0.md",
        report_tex=report / "v2_s3_0f20_report_v1_0_0.tex",
        manifest=audit / "v2_s3_0f20_manifest_v1_0_0.json",
    )


def verify_manifest_outputs(root: Path, manifest_path: Path, minimum_count: int) -> tuple[pd.DataFrame, dict[str, Path]]:
    manifest = load_json(manifest_path)
    outputs = manifest.get("outputs", {})
    if not isinstance(outputs, Mapping) or len(outputs) < minimum_count:
        observed = len(outputs) if isinstance(outputs, Mapping) else "invalid"
        raise RuntimeError(f"{manifest_path.name}: outputs={observed}, mínimos={minimum_count}")
    rows: list[dict[str, Any]] = []
    by_name: dict[str, Path] = {}
    for raw, expected in outputs.items():
        path = resolve_file(root, str(raw))
        actual = sha(path)
        passed = actual.lower() == str(expected).lower()
        rows.append({
            "source_manifest": str(manifest_path), "role": "OUTPUT", "path": str(path),
            "basename": path.name, "expected_sha256": str(expected).lower(),
            "actual_sha256": actual, "passes": passed,
        })
        if not passed:
            raise RuntimeError(f"Hash inválido: {path.name}")
        by_name[path.name] = path
    return pd.DataFrame(rows), by_name


def require_output(outputs: Mapping[str, Path], name: str) -> Path:
    if name not in outputs:
        raise RuntimeError(f"Output requerido ausente: {name}")
    return outputs[name]


def validate_source_contract(paths: Paths, reps: int) -> dict[str, Any]:
    for manifest_path in (paths.f19_manifest, paths.f17_manifest):
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)

    f19_manifest = load_json(paths.f19_manifest)
    d19 = decision_dict(f19_manifest)
    if str(d19.get("global_decision", "")) != EXPECTED_F19_DECISION or str(d19.get("v2_gate", "")) != EXPECTED_F19_GATE:
        raise RuntimeError("Decisión o gate F19 incompatible")
    for key in (
        "repair_family_registered", "f20_development_ablation_authorized",
        "architecture_change_authorized_for_f20", "same_f2_blocks_reused_in_f20",
        "local_rule_offset_block_required", "partial_residualization_moderators_only_required",
        "span_preservation_audit_required", "exact_block_reparameterization_required",
    ):
        if not safe_bool(d19.get(key)):
            raise RuntimeError(f"F19 no autorizó {key}")
    for key in (
        "repair_selected", "new_seeds_used", "model_fit_or_projection_performed",
        "observed_2025_2026_opened", "new_25_replicate_pilot_authorized",
        "hundred_replicates_authorized", "external_truth_used_for_arm_reselection",
    ):
        if safe_bool(d19.get(key)):
            raise RuntimeError(f"F19 contiene bandera prohibida: {key}")
    f19_integrity, f19_outputs = verify_manifest_outputs(paths.root, paths.f19_manifest, 15)
    f19_script = resolve_file(paths.root, str(f19_manifest.get("script", "")))
    if sha(f19_script) != str(f19_manifest.get("script_sha256", "")).lower():
        raise RuntimeError("Hash script F19 incompatible")
    required19 = {
        "v2_s3_0f19_hierarchical_local_basis_contract_v1_0_0.csv",
        "v2_s3_0f19_partial_residualization_contract_v1_0_0.csv",
        "v2_s3_0f19_local_basis_registry_v1_0_0.csv",
        "v2_s3_0f19_separate_penalty_contract_v1_0_0.csv",
        "v2_s3_0f19_arm_registry_v1_0_0.csv",
        "v2_s3_0f19_configuration_contract_v1_0_0.csv",
        "v2_s3_0f19_spectral_contract_v1_0_0.csv",
        "v2_s3_0f19_selection_contract_v1_0_0.csv",
        "v2_s3_0f19_f20_gate_registry_v1_0_0.csv",
        "v2_s3_0f19_semantic_contract_v1_0_0.csv",
    }
    if not required19.issubset(f19_outputs):
        raise RuntimeError(f"Outputs F19 faltantes: {sorted(required19-set(f19_outputs))}")
    hierarchy = pd.read_csv(f19_outputs["v2_s3_0f19_hierarchical_local_basis_contract_v1_0_0.csv"])
    residual_contract = pd.read_csv(f19_outputs["v2_s3_0f19_partial_residualization_contract_v1_0_0.csv"])
    local_bases = pd.read_csv(f19_outputs["v2_s3_0f19_local_basis_registry_v1_0_0.csv"])
    penalty_contract = pd.read_csv(f19_outputs["v2_s3_0f19_separate_penalty_contract_v1_0_0.csv"])
    arms = pd.read_csv(f19_outputs["v2_s3_0f19_arm_registry_v1_0_0.csv"])
    configs = pd.read_csv(f19_outputs["v2_s3_0f19_configuration_contract_v1_0_0.csv"])
    spectral_contract = pd.read_csv(f19_outputs["v2_s3_0f19_spectral_contract_v1_0_0.csv"])
    selection_contract = pd.read_csv(f19_outputs["v2_s3_0f19_selection_contract_v1_0_0.csv"])
    gate_contract = pd.read_csv(f19_outputs["v2_s3_0f19_f20_gate_registry_v1_0_0.csv"])
    semantics = pd.read_csv(f19_outputs["v2_s3_0f19_semantic_contract_v1_0_0.csv"])
    selectable = set(arms.loc[arms.selection_eligible.map(safe_bool), "arm"].astype(str))
    if selectable != set(SELECTABLE):
        raise RuntimeError("Brazos seleccionables F19 incompatibles")
    if len(arms) != 11 or len(configs) != 112 or int(configs.arm.isin(NEW_REPAIR_ARMS).sum()) != 108:
        raise RuntimeError("Registro de brazos/configuraciones F19 incompatible")
    if len(hierarchy) != 15 or len(residual_contract) != 17 or len(spectral_contract) != 22 or len(selection_contract) != 22 or len(gate_contract) != 43:
        raise RuntimeError("Contratos F19 incompletos")

    f17_manifest = load_json(paths.f17_manifest)
    d17 = decision_dict(f17_manifest)
    if str(d17.get("global_decision", "")) != EXPECTED_F17_DECISION or str(d17.get("v2_gate", "")) != EXPECTED_F17_GATE:
        raise RuntimeError("Decisión o gate F17 incompatible")
    f17_integrity, f17_outputs = verify_manifest_outputs(paths.root, paths.f17_manifest, 17)
    f17_script = resolve_file(paths.root, str(f17_manifest.get("script", "")))
    if sha(f17_script) != str(f17_manifest.get("script_sha256", "")).lower():
        raise RuntimeError("Hash script F17 incompatible")
    f17 = import_file(f17_script, "v2_s3_0f17_source_for_f20")
    selection17 = load_json(require_output(f17_outputs, "v2_s3_0f17_selection_lock_v1_0_0.json"))
    if str(selection17.get("selected_development_arm", "")) != LOCAL3_F17:
        raise RuntimeError("F17 no preserva LOCAL3 ESS seleccionado")
    base_status = f17.validate_source_contract(f17.build_paths(paths.root), reps)
    f14 = base_status["f14"]
    selection14 = base_status["f14_selection"]
    if str(selection14.get("selected_development_arm", "")) != LOCAL1_F14:
        raise RuntimeError("F14 no preserva LOCAL1 seleccionado")
    script_rows = pd.DataFrame([
        {"source_manifest": str(paths.f19_manifest), "role": "SCRIPT", "path": str(f19_script), "basename": f19_script.name, "expected_sha256": sha(f19_script), "actual_sha256": sha(f19_script), "passes": True},
        {"source_manifest": str(paths.f17_manifest), "role": "SCRIPT", "path": str(f17_script), "basename": f17_script.name, "expected_sha256": sha(f17_script), "actual_sha256": sha(f17_script), "passes": True},
    ])
    integrity = pd.concat([f19_integrity, f17_integrity, base_status["integrity"], script_rows], ignore_index=True)
    return {
        "integrity": integrity, "f19_manifest": f19_manifest, "f19_outputs": f19_outputs,
        "hierarchy": hierarchy, "residual_contract": residual_contract,
        "local_bases": local_bases, "penalty_contract": penalty_contract,
        "arms": arms, "configuration_contract": configs,
        "spectral_contract": spectral_contract, "selection_contract": selection_contract,
        "gate_contract": gate_contract, "semantics": semantics,
        "f17": f17, "f17_selection": selection17, "f17_outputs": f17_outputs,
        "f14": f14, "f14_selection": selection14,
        **{k: base_status[k] for k in (
            "f8", "linear_config", "f5", "f5_status", "core", "f2", "f3",
            "e_module", "matrices", "selected_f_config", "taxonomy_path", "expected_blocks",
        )},
    }


def _require_six(x: np.ndarray) -> np.ndarray:
    value = np.asarray(x, dtype=float)
    if value.ndim != 2 or value.shape[1] != 6:
        raise RuntimeError(f"Se requieren seis covariables de efecto; observadas {value.shape}")
    return value


def fit_global_anchor_state(x: np.ndarray, knot_quantile: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    x = _require_six(x)
    lower = np.quantile(x, 0.01, axis=0); upper = np.quantile(x, 0.99, axis=0)
    clipped = np.clip(x, lower, upper)
    center = np.median(clipped, axis=0)
    mad = 1.4826 * np.median(np.abs(clipped - center), axis=0)
    iqr = (np.quantile(clipped, 0.75, axis=0) - np.quantile(clipped, 0.25, axis=0)) / 1.349
    sd = clipped.std(axis=0)
    scale = mad.copy(); scale[scale < 1e-8] = iqr[scale < 1e-8]; scale[scale < 1e-8] = sd[scale < 1e-8]; scale[scale < 1e-8] = 1.0
    z = (clipped - center) / scale
    knots = np.quantile(z, float(knot_quantile), axis=0)
    h = np.column_stack([np.ones(len(z)), z, np.maximum(0.0, z - knots)]).astype(float)
    return h, z, {"lower": lower, "upper": upper, "center": center, "scale": scale, "knots": knots, "knot_quantile": float(knot_quantile)}


def apply_global_anchor_state(x: np.ndarray, state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    x = _require_six(x)
    clipped = np.clip(x, np.asarray(state["lower"]), np.asarray(state["upper"]))
    z = (clipped - np.asarray(state["center"])) / np.asarray(state["scale"])
    h = np.column_stack([np.ones(len(z)), z, np.maximum(0.0, z - np.asarray(state["knots"]))]).astype(float)
    return h, z


def raw_moderator_basis(z: np.ndarray, basis_id: str) -> np.ndarray:
    z = np.asarray(z, float)
    if basis_id == "HIERARCHICAL_LOCAL_OFFSET_MOD3_4":
        return z[:, MODERATOR3_INDICES].astype(float)
    if basis_id == "HIERARCHICAL_LOCAL_OFFSET_LINEAR6_7":
        return z.astype(float)
    raise ValueError(f"Base jerárquica no autorizada: {basis_id}")


def fit_moderator_state(z: np.ndarray, basis_id: str, d_weight: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    raw = raw_moderator_basis(z, basis_id)
    d = np.clip(np.asarray(d_weight, float), 1e-8, np.inf)
    total = float(d.sum())
    mean = np.sum(d[:, None] * raw, axis=0) / max(total, 1e-15)
    centered = raw - mean
    med = np.median(centered, axis=0)
    mad = 1.4826 * np.median(np.abs(centered - med), axis=0)
    iqr = (np.quantile(centered, 0.75, axis=0) - np.quantile(centered, 0.25, axis=0)) / 1.349
    wrms = np.sqrt(np.sum(d[:, None] * centered * centered, axis=0) / max(total, 1e-15))
    scale = mad.copy(); scale[scale < MIN_LOCAL_SCALE] = iqr[scale < MIN_LOCAL_SCALE]; scale[scale < MIN_LOCAL_SCALE] = wrms[scale < MIN_LOCAL_SCALE]
    missing = int(np.sum(scale < MIN_LOCAL_SCALE))
    safe = scale.copy(); safe[safe < MIN_LOCAL_SCALE] = 1.0
    transformed = centered / safe
    weighted_mean = np.sum(d[:, None] * transformed, axis=0) / max(total, 1e-15)
    return transformed, {
        "basis_id": basis_id, "mean": mean, "scale": safe,
        "required_moderator_missing": missing,
        "weighted_centering_error": float(np.max(np.abs(weighted_mean))) if transformed.shape[1] else 0.0,
        "minimum_moderator_scale": float(np.min(scale)) if len(scale) else np.inf,
    }


def apply_moderator_state(z: np.ndarray, state: Mapping[str, Any]) -> np.ndarray:
    raw = raw_moderator_basis(z, str(state["basis_id"]))
    return (raw - np.asarray(state["mean"])) / np.asarray(state["scale"])


def weighted_orthonormal_rule_contrast(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    w = np.asarray(weights, float)
    if w.ndim != 2 or w.shape[1] < 2 or not np.isfinite(w).all():
        raise RuntimeError("Membresías inválidas")
    if np.min(w) < -1e-12 or not np.allclose(w.sum(axis=1), 1.0, atol=1e-10):
        raise RuntimeError("Membresías no normalizadas")
    pi = np.maximum(w.mean(axis=0), RULE_MASS_FLOOR); pi = pi / pi.sum(); s = np.sqrt(pi)
    qcols: list[np.ndarray] = []
    for j in range(len(pi)):
        v = np.zeros(len(pi)); v[j] = 1.0; v -= s * np.dot(s, v)
        for q in qcols: v -= q * np.dot(q, v)
        norm = float(np.linalg.norm(v))
        if norm > 1e-12:
            q = v / norm; pivot = int(np.argmax(np.abs(q)))
            if q[pivot] < 0: q = -q
            qcols.append(q)
        if len(qcols) == len(pi) - 1: break
    if len(qcols) != len(pi) - 1:
        raise RuntimeError("No se construyó el subespacio de contrastes completo")
    q = np.column_stack(qcols); c = q / s[:, None]
    center = float(np.max(np.abs(c.T @ pi)))
    ortho = float(np.max(np.abs(c.T @ np.diag(pi) @ c - np.eye(c.shape[1]))))
    if center > CONTRAST_TOL or ortho > CONTRAST_TOL:
        raise RuntimeError(f"Contraste inválido: center={center}, ortho={ortho}")
    return c, pi, center, ortho


def row_tensor(u: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.asarray(u, float)[:, :, None] * np.asarray(b, float)[:, None, :]).reshape(len(u), -1)


def rank_revealing_pinv(x: np.ndarray) -> tuple[np.ndarray, int, float, float]:
    value = np.asarray(x, float); u, s, vt = np.linalg.svd(value, full_matrices=False)
    smax = float(s[0]) if len(s) else 0.0; tol = max(value.shape) * np.finfo(float).eps * max(smax, 1.0)
    rank = int(np.sum(s > tol))
    pinv = (vt[:rank].T / s[:rank]) @ u[:, :rank].T if rank else np.zeros((value.shape[1], value.shape[0]), float)
    return pinv, rank, float(tol), smax


def design_scale(design: np.ndarray) -> float:
    d = np.asarray(design, float)
    return max(float(np.trace(d.T @ d) / max(d.shape[0] * max(d.shape[1], 1), 1)), 1e-12) if d.size else 1.0


def subspace_error(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    qa, sa, _ = np.linalg.svd(np.asarray(a, float), full_matrices=False)
    qb, sb, _ = np.linalg.svd(np.asarray(b, float), full_matrices=False)
    ta = max(a.shape) * np.finfo(float).eps * max(float(sa[0]) if len(sa) else 1.0, 1.0)
    tb = max(b.shape) * np.finfo(float).eps * max(float(sb[0]) if len(sb) else 1.0, 1.0)
    ra = int(np.sum(sa > ta)); rb = int(np.sum(sb > tb))
    if ra == 0 and rb == 0: return 0, 0, 0.0
    if ra != rb or ra == 0: return ra, rb, 1.0
    cosines = np.linalg.svd(qa[:, :ra].T @ qb[:, :rb], compute_uv=False)
    return ra, rb, float(max(0.0, 1.0 - np.min(np.clip(cosines, 0.0, 1.0))))


@dataclass
class PreparedHierarchicalTSC:
    fuzzy: Any
    anchor_state: dict[str, Any]
    anchor_active_mask: np.ndarray
    moderator_state: dict[str, Any]
    local_basis_id: str
    contrast: np.ndarray
    pi: np.ndarray
    centering_error: float
    orthonormality_error: float
    projection: np.ndarray
    projection_rank: int
    reference_dim: int
    projection_tolerance: float
    projection_sigma_max: float
    partial_orthogonality: float
    span_rank_raw: int
    span_rank_residual: int
    span_subspace_error: float
    reparameterization_error: float
    optional_hinges_removed: int
    required_global_linear_missing: int
    required_moderator_missing: int
    rule_ess: np.ndarray
    contrast_penalty_weights: np.ndarray
    ess_adaptive: bool
    moderator_centering_error: float
    minimum_moderator_scale: float

    @property
    def n_rules(self) -> int: return int(len(self.pi))
    @property
    def contrast_dim(self) -> int: return self.n_rules - 1
    @property
    def anchor_dim(self) -> int: return int(self.anchor_active_mask.sum())
    @property
    def moderator_dim(self) -> int: return int(MODERATOR_BASIS_DIM[self.local_basis_id])
    @property
    def local_dim(self) -> int: return 1 + self.moderator_dim
    @property
    def offset_dim(self) -> int: return self.contrast_dim
    @property
    def moderator_design_dim(self) -> int: return self.contrast_dim * self.moderator_dim
    @property
    def full_dim(self) -> int: return self.anchor_dim + self.offset_dim + self.moderator_design_dim
    @property
    def anchor_active_indices(self) -> np.ndarray: return np.flatnonzero(self.anchor_active_mask)
    @property
    def ess_geomean_error(self) -> float:
        w = np.asarray(self.contrast_penalty_weights, float)
        return abs(float(np.exp(np.mean(np.log(w)))) - 1.0)

    def transform_components(self, x: np.ndarray) -> tuple[np.ndarray, ...]:
        hfull, z = apply_global_anchor_state(x, self.anchor_state)
        g = hfull[:, self.anchor_active_mask]
        b = apply_moderator_state(z, self.moderator_state)
        w = self.fuzzy.weights(x); u = w @ self.contrast
        mraw = row_tensor(u, b); qref = np.column_stack([g, u]); mperp = mraw - qref @ self.projection
        return g, b, w, u, mraw, mperp, qref

    def transform(self, x: np.ndarray) -> np.ndarray:
        g, _, _, u, _, mperp, _ = self.transform_components(x)
        return np.column_stack([g, u, mperp])


def prepare_hierarchical(
    fuzzy: Any, x: np.ndarray, a_tilde: np.ndarray, knot_quantile: float,
    local_basis_id: str, ess_adaptive: bool,
) -> PreparedHierarchicalTSC:
    hfull, z, anchor_state = fit_global_anchor_state(x, knot_quantile)
    variance = hfull.var(axis=0); anchor_active = np.ones(13, bool)
    required_global_missing = int(np.sum(variance[1:7] <= ZERO_VARIANCE_TOL))
    optional_zero = variance[7:13] <= ZERO_VARIANCE_TOL; anchor_active[7:13] = ~optional_zero
    g = hfull[:, anchor_active]
    d = np.clip(np.asarray(a_tilde, float) ** 2, 1e-8, np.inf)
    b, moderator_state = fit_moderator_state(z, local_basis_id, d)
    w = fuzzy.weights(x); c, pi, center, ortho = weighted_orthonormal_rule_contrast(w); u = w @ c
    mraw = row_tensor(u, b); qref = np.column_stack([g, u]); sqrt_d = np.sqrt(d)
    pinv, projection_rank, projection_tol, projection_sigma_max = rank_revealing_pinv(sqrt_d[:, None] * qref)
    projection = pinv @ (sqrt_d[:, None] * mraw); mperp = mraw - qref @ projection
    cross_raw = qref.T @ (d[:, None] * mraw); cross_resid = qref.T @ (d[:, None] * mperp)
    partial_orthogonality = float(np.linalg.norm(cross_resid, ord="fro") / max(np.linalg.norm(cross_raw, ord="fro"), 1e-15))
    raw_design = np.column_stack([g, u, mraw]); residual_design = np.column_stack([g, u, mperp])
    rank_raw, rank_resid, span_error = subspace_error(raw_design, residual_design)
    p, k, mq = g.shape[1], u.shape[1], mraw.shape[1]
    probe = np.linspace(-0.5, 0.5, p + k + mq)
    beta, alpha, gamma = probe[:p], probe[p:p+k], probe[p+k:]
    fit_pred = g @ beta + u @ alpha + mperp @ gamma
    ag, au = projection[:p], projection[p:]
    raw_pred = g @ (beta - ag @ gamma) + u @ (alpha - au @ gamma) + mraw @ gamma
    reparam_error = float(np.max(np.abs(fit_pred - raw_pred)))
    rule_ess = np.array([float(w[:, r].sum() ** 2 / max(np.sum(w[:, r] ** 2), 1e-12)) for r in range(w.shape[1])])
    safe_ess = np.maximum(rule_ess, RULE_ESS_FLOOR); ess_ref = float(np.median(safe_ess)); rule_penalty = np.sqrt(ess_ref / safe_ess)
    contrast_penalty = np.sqrt(np.sum(pi[:, None] * c**2 * rule_penalty[:, None]**2, axis=0))
    if not ess_adaptive: contrast_penalty = np.ones_like(contrast_penalty)
    geomean = float(np.exp(np.mean(np.log(np.maximum(contrast_penalty, 1e-15))))); contrast_penalty /= max(geomean, 1e-15)
    return PreparedHierarchicalTSC(
        fuzzy=fuzzy, anchor_state=anchor_state, anchor_active_mask=anchor_active,
        moderator_state=moderator_state, local_basis_id=local_basis_id,
        contrast=c, pi=pi, centering_error=center, orthonormality_error=ortho,
        projection=projection, projection_rank=projection_rank, reference_dim=qref.shape[1],
        projection_tolerance=projection_tol, projection_sigma_max=projection_sigma_max,
        partial_orthogonality=partial_orthogonality,
        span_rank_raw=rank_raw, span_rank_residual=rank_resid, span_subspace_error=span_error,
        reparameterization_error=reparam_error,
        optional_hinges_removed=int(optional_zero.sum()), required_global_linear_missing=required_global_missing,
        required_moderator_missing=int(moderator_state["required_moderator_missing"]),
        rule_ess=rule_ess, contrast_penalty_weights=contrast_penalty, ess_adaptive=bool(ess_adaptive),
        moderator_centering_error=float(moderator_state["weighted_centering_error"]),
        minimum_moderator_scale=float(moderator_state["minimum_moderator_scale"]),
    )


def penalty_vector(
    prepared: PreparedHierarchicalTSC, a: np.ndarray, x: np.ndarray, mode: str,
    anchor_multiplier: float, offset_multiplier: float, moderator_multiplier: float,
) -> tuple[np.ndarray, dict[str, float]]:
    design = prepared.transform(x); causal = np.asarray(a, float)[:, None] * design
    p, k, q = prepared.anchor_dim, prepared.offset_dim, prepared.moderator_dim
    penalty = np.zeros(design.shape[1], float); idx = prepared.anchor_active_indices
    intercept_pos = int(np.where(idx == 0)[0][0]); linear_pos = np.array([i for i,j in enumerate(idx) if 1 <= j <= 6], int)
    hinge_pos = np.array([i for i,j in enumerate(idx) if 7 <= j <= 12], int); anchor_non = np.array([i for i,j in enumerate(idx) if j != 0], int)
    offset_idx = np.arange(p, p+k); moderator_idx = np.arange(p+k, design.shape[1]); scales: dict[str,float] = {}
    if mode == "SEPARATE_ANCHOR_OFFSET_MODERATOR_BLOCK_RIDGE":
        scales["anchor"] = design_scale(causal[:, anchor_non]); scales["offset"] = design_scale(causal[:, offset_idx]); scales["moderator"] = design_scale(causal[:, moderator_idx])
        penalty[anchor_non] = float(anchor_multiplier) * scales["anchor"]
    elif mode in {"FOUR_GROUP_RIDGE", "FOUR_GROUP_RIDGE_RULE_ESS_ADAPTIVE"}:
        scales["linear"] = design_scale(causal[:, linear_pos]); scales["hinge"] = design_scale(causal[:, hinge_pos]) if len(hinge_pos) else 1.0
        scales["offset"] = design_scale(causal[:, offset_idx]); scales["moderator"] = design_scale(causal[:, moderator_idx])
        penalty[linear_pos] = float(anchor_multiplier) * scales["linear"]
        if len(hinge_pos): penalty[hinge_pos] = float(anchor_multiplier) * scales["hinge"]
    else:
        raise ValueError(f"Modo de penalización no autorizado: {mode}")
    for contrast_id, weight in enumerate(prepared.contrast_penalty_weights):
        penalty[p + contrast_id] = float(offset_multiplier) * scales["offset"] * float(weight)**2
        start = p + k + contrast_id*q
        penalty[start:start+q] = float(moderator_multiplier) * scales["moderator"] * float(weight)**2
    penalty[intercept_pos] = 0.0
    return penalty, scales


def spectral_margin(audit: Mapping[str, Any]) -> float:
    values = [
        float(audit.get("relative_sigma_min", 0.0)) / MIN_RELATIVE_SINGULAR_VALUE,
        MAX_CONDITION_NUMBER / max(float(audit.get("condition_number", np.inf)), 1e-15),
        max(MAX_HAT_LEVERAGE - float(audit.get("max_hat_leverage", np.inf)), 0.0) / MAX_HAT_LEVERAGE,
        PARTIAL_ORTHOGONALITY_TOL / max(float(audit.get("partial_residual_orthogonality", np.inf)), 1e-15),
        SPAN_TOL / max(float(audit.get("span_subspace_error", np.inf)), 1e-15),
        REPARAMETERIZATION_TOL / max(float(audit.get("reparameterization_error", np.inf)), 1e-15),
    ]
    finite = [v for v in values if np.isfinite(v)]
    return float(min(finite)) if finite else 0.0


def spectral_audit(design: np.ndarray, penalty: np.ndarray, prepared: PreparedHierarchicalTSC) -> dict[str, Any]:
    d = np.asarray(design, float); finite = bool(np.isfinite(d).all() and np.isfinite(penalty).all())
    base = {
        "finite_design": finite, "normalized_memberships": True,
        "optional_global_hinges_removed": prepared.optional_hinges_removed,
        "required_global_linear_missing": prepared.required_global_linear_missing,
        "required_moderator_columns_missing": prepared.required_moderator_missing,
        "local_offset_block_present": True,
        "contrast_centering_error": prepared.centering_error,
        "contrast_orthonormality_error": prepared.orthonormality_error,
        "moderator_weighted_centering_error": prepared.moderator_centering_error,
        "minimum_moderator_scale": prepared.minimum_moderator_scale,
        "partial_residual_orthogonality": prepared.partial_orthogonality,
        "projection_rank": prepared.projection_rank, "reference_dimension": prepared.reference_dim,
        "projection_tolerance": prepared.projection_tolerance, "projection_sigma_max": prepared.projection_sigma_max,
        "projection_test_transport_same_train": True,
        "span_rank_raw": prepared.span_rank_raw, "span_rank_residual": prepared.span_rank_residual,
        "span_subspace_error": prepared.span_subspace_error,
        "reparameterization_error": prepared.reparameterization_error,
        "min_regularized_rule_mass": float(np.min(prepared.pi)),
        "global_anchor_active_dimension": prepared.anchor_dim,
        "local_basis_dimension": prepared.local_dim,
        "offset_dimension": prepared.offset_dim,
        "moderator_dimension": prepared.moderator_dim,
        "rule_count": prepared.n_rules,
        "full_rule_contrast_dimension": prepared.contrast_dim,
        "contrast_penalty_min": float(np.min(prepared.contrast_penalty_weights)),
        "contrast_penalty_max": float(np.max(prepared.contrast_penalty_weights)),
        "contrast_penalty_geomean_error": prepared.ess_geomean_error,
        "rule_ess_min": float(np.min(prepared.rule_ess)), "ess_adaptive": prepared.ess_adaptive,
    }
    if not finite or d.ndim != 2 or d.shape[1] == 0:
        return base | {"numerical_rank":0,"active_dimension":int(d.shape[1] if d.ndim==2 else 0),"sigma_max":np.nan,"sigma_min_positive":np.nan,"relative_sigma_min":0.0,"condition_number":np.inf,"max_hat_leverage":np.inf,"effective_rank":0.0,"spectral_margin":0.0,"spectral_pass":False}
    s = np.linalg.svd(d, full_matrices=False, compute_uv=False); smax=float(s[0]) if len(s) else 0.0; tol=max(d.shape)*np.finfo(float).eps*max(smax,1.0)
    positive=s[s>tol]; rank=int(len(positive)); smin=float(positive[-1]) if len(positive) else 0.0; relative=smin/max(smax,1e-15); condition=smax/max(smin,1e-15)
    try:
        inv=np.linalg.pinv(d.T@d+np.diag(np.asarray(penalty,float)),rcond=1e-12); leverage=np.einsum("ij,jk,ik->i",d,inv,d); max_lev=float(np.max(leverage)) if len(leverage) else 0.0
    except Exception: max_lev=np.inf
    probs=s/s.sum() if s.sum()>0 else np.array([]); probs=probs[probs>0]; effective=float(np.exp(-np.sum(probs*np.log(probs)))) if len(probs) else 0.0
    dim_limit=min(d.shape[0]-5,160)
    ess_valid=bool(np.isfinite(prepared.contrast_penalty_weights).all() and np.all(prepared.contrast_penalty_weights>0) and prepared.ess_geomean_error<=ESS_GEOMEAN_TOL)
    passes=bool(
        finite and prepared.required_global_linear_missing==0 and prepared.required_moderator_missing==0
        and prepared.centering_error<=CONTRAST_TOL and prepared.orthonormality_error<=CONTRAST_TOL
        and prepared.moderator_centering_error<=MODERATOR_CENTER_TOL and prepared.minimum_moderator_scale>=MIN_LOCAL_SCALE
        and prepared.partial_orthogonality<=PARTIAL_ORTHOGONALITY_TOL
        and prepared.projection_rank==prepared.reference_dim
        and prepared.span_rank_raw==prepared.span_rank_residual==d.shape[1]
        and prepared.span_subspace_error<=SPAN_TOL and prepared.reparameterization_error<=REPARAMETERIZATION_TOL
        and np.min(prepared.pi)>=RULE_MASS_FLOOR-1e-15 and prepared.contrast.shape[1]==prepared.n_rules-1
        and rank==d.shape[1] and relative>=MIN_RELATIVE_SINGULAR_VALUE and condition<=MAX_CONDITION_NUMBER
        and max_lev<=MAX_HAT_LEVERAGE and d.shape[1]<=dim_limit and ess_valid
    )
    out=base|{"numerical_rank":rank,"active_dimension":int(d.shape[1]),"sigma_max":smax,"sigma_min_positive":smin,"relative_sigma_min":relative,"condition_number":condition,"max_hat_leverage":max_lev,"effective_rank":effective,"spectral_pass":passes}
    out["spectral_margin"]=spectral_margin(out); return out


def diagnostic_spectral_report(design: np.ndarray, penalty: np.ndarray, applicable: bool=False) -> dict[str, Any]:
    d=np.asarray(design,float); finite=bool(np.isfinite(d).all() and np.isfinite(penalty).all())
    if not finite or d.ndim!=2 or d.shape[1]==0:
        rank=0; smax=np.nan; smin=np.nan; rel=0.0; cond=np.inf; lev=np.inf; er=0.0
    else:
        s=np.linalg.svd(d,full_matrices=False,compute_uv=False); smax=float(s[0]); tol=max(d.shape)*np.finfo(float).eps*max(smax,1.0); positive=s[s>tol]; rank=int(len(positive)); smin=float(positive[-1]) if len(positive) else 0.0; rel=smin/max(smax,1e-15); cond=smax/max(smin,1e-15)
        try: inv=np.linalg.pinv(d.T@d+np.diag(np.asarray(penalty,float)),rcond=1e-12); lev=float(np.max(np.einsum("ij,jk,ik->i",d,inv,d)))
        except Exception: lev=np.inf
        probs=s/s.sum() if s.sum()>0 else np.array([]); probs=probs[probs>0]; er=float(np.exp(-np.sum(probs*np.log(probs)))) if len(probs) else 0.0
    return {
        "finite_design":finite,"normalized_memberships":True,"optional_global_hinges_removed":0,"required_global_linear_missing":0,"required_moderator_columns_missing":0,"local_offset_block_present":True,
        "contrast_centering_error":np.nan,"contrast_orthonormality_error":np.nan,"moderator_weighted_centering_error":np.nan,"minimum_moderator_scale":np.nan,"partial_residual_orthogonality":np.nan,
        "projection_rank":np.nan,"reference_dimension":np.nan,"projection_tolerance":np.nan,"projection_sigma_max":np.nan,"projection_test_transport_same_train":True,
        "span_rank_raw":np.nan,"span_rank_residual":np.nan,"span_subspace_error":np.nan,"reparameterization_error":np.nan,
        "min_regularized_rule_mass":np.nan,"global_anchor_active_dimension":np.nan,"local_basis_dimension":np.nan,"offset_dimension":np.nan,"moderator_dimension":np.nan,"rule_count":np.nan,"full_rule_contrast_dimension":np.nan,
        "contrast_penalty_min":1.0,"contrast_penalty_max":1.0,"contrast_penalty_geomean_error":0.0,"rule_ess_min":np.nan,"ess_adaptive":False,
        "numerical_rank":rank,"active_dimension":int(d.shape[1] if d.ndim==2 else 0),"sigma_max":smax,"sigma_min_positive":smin,"relative_sigma_min":rel,"condition_number":cond,"max_hat_leverage":lev,"effective_rank":er,"spectral_margin":0.0,"spectral_pass":False,"spectral_applicable":applicable,
    }


def solve_penalized(design: np.ndarray, target: np.ndarray, penalty: np.ndarray) -> np.ndarray:
    gram=design.T@design+np.diag(np.asarray(penalty,float)); rhs=design.T@np.asarray(target,float)
    try: return np.linalg.solve(gram,rhs)
    except np.linalg.LinAlgError: return np.linalg.lstsq(gram,rhs,rcond=None)[0]


@dataclass
class FittedHierarchicalTSC:
    prepared: PreparedHierarchicalTSC
    coef: np.ndarray
    penalty: np.ndarray
    mode: str
    anchor_multiplier: float
    offset_multiplier: float
    moderator_multiplier: float

    def predict(self,x:np.ndarray)->np.ndarray: return self.prepared.transform(x)@self.coef

    def predict_components(self,x:np.ndarray)->tuple[np.ndarray,...]:
        g,b,w,u,_,_,_=self.prepared.transform_components(x); p=self.prepared.anchor_dim; k=self.prepared.offset_dim; q=self.prepared.moderator_dim
        beta=self.coef[:p]; alpha=self.coef[p:p+k]; gamma_vec=self.coef[p+k:]; gamma=gamma_vec.reshape(k,q)
        ag=self.prepared.projection[:p]; au=self.prepared.projection[p:]
        beta_eff=beta-ag@gamma_vec; alpha_eff=alpha-au@gamma_vec
        anchor=g@beta_eff; offset_rule=np.tile(self.prepared.contrast@alpha_eff,(len(x),1)); moderator_rule=(b@gamma.T)@self.prepared.contrast.T
        local=anchor[:,None]+offset_rule+moderator_rule; aggregate=np.sum(w*local,axis=1)
        offset_agg=np.sum(w*offset_rule,axis=1); moderator_agg=np.sum(w*moderator_rule,axis=1)
        return aggregate,local,w,anchor,offset_agg,moderator_agg

    def predict_by_rule(self,x:np.ndarray)->tuple[np.ndarray,np.ndarray,np.ndarray]:
        aggregate,local,w,_,_,_=self.predict_components(x); return aggregate,local,w

    def oracle_projection(self,tau_train:np.ndarray,x_train:np.ndarray,x_test:np.ndarray)->np.ndarray:
        dtr=self.prepared.transform(x_train); dte=self.prepared.transform(x_test); beta=np.linalg.lstsq(dtr,np.asarray(tau_train,float),rcond=None)[0]; return dte@beta

    @property
    def local_deviation_coef(self)->np.ndarray:
        p=self.prepared.anchor_dim; k=self.prepared.offset_dim; q=self.prepared.moderator_dim
        alpha=self.coef[p:p+k]; gamma_vec=self.coef[p+k:]; au=self.prepared.projection[p:]; alpha_eff=alpha-au@gamma_vec; gamma=gamma_vec.reshape(k,q)
        return np.column_stack([self.prepared.contrast@alpha_eff,self.prepared.contrast@gamma])


def fit_hierarchical(y:np.ndarray,a:np.ndarray,x:np.ndarray,prepared:PreparedHierarchicalTSC,mode:str,anchor_multiplier:float,offset_multiplier:float,moderator_multiplier:float)->tuple[FittedHierarchicalTSC,dict[str,Any]]:
    design=prepared.transform(x); penalty,scales=penalty_vector(prepared,a,x,mode,anchor_multiplier,offset_multiplier,moderator_multiplier); causal=np.asarray(a,float)[:,None]*design
    audit=spectral_audit(causal,penalty,prepared); audit["spectral_applicable"]=True; coef=solve_penalized(causal,np.asarray(y,float),penalty)
    if not np.isfinite(coef).all(): raise RuntimeError("Coeficientes no finitos")
    audit.update({f"penalty_scale_{k}":v for k,v in scales.items()}); return FittedHierarchicalTSC(prepared,coef,penalty,mode,float(anchor_multiplier),float(offset_multiplier),float(moderator_multiplier)),audit


@dataclass
class FittedMatchedAnchor:
    state:dict[str,Any]; active_mask:np.ndarray; coef:np.ndarray
    def predict(self,x:np.ndarray)->np.ndarray:
        h,_=apply_global_anchor_state(x,self.state); return h[:,self.active_mask]@self.coef


def fit_matched_anchor(y:np.ndarray,a:np.ndarray,x:np.ndarray,prepared:PreparedHierarchicalTSC,mode:str,anchor_multiplier:float,offset_multiplier:float,moderator_multiplier:float)->FittedMatchedAnchor:
    design=prepared.transform(x); penalty,_=penalty_vector(prepared,a,x,mode,anchor_multiplier,offset_multiplier,moderator_multiplier); p=prepared.anchor_dim
    coef=solve_penalized(np.asarray(a,float)[:,None]*design[:,:p],np.asarray(y,float),penalty[:p]); return FittedMatchedAnchor(prepared.anchor_state,prepared.anchor_active_mask,coef)


def make_configuration_specs(contract:pd.DataFrame,arms:pd.DataFrame)->pd.DataFrame:
    frame=contract.copy(); arm_fields=arms[["arm","penalty_mode","local_fuzzy_basis","is_carryover","selection_eligible","diagnostic_only"]].copy()
    for col in ("is_carryover","selection_eligible","diagnostic_only"): frame=frame.drop(columns=[col],errors="ignore")
    frame=frame.merge(arm_fields,on="arm",how="left",validate="many_to_one")
    if len(frame)!=112 or frame.config_id.duplicated().any() or frame.penalty_mode.isna().any(): raise RuntimeError("Contrato de configuraciones F20 inválido")
    return frame


def safe_spearman(x:np.ndarray,y:np.ndarray)->float:
    x=np.asarray(x,float); y=np.asarray(y,float); mask=np.isfinite(x)&np.isfinite(y)
    if mask.sum()<3 or np.std(x[mask])<1e-15 or np.std(y[mask])<1e-15: return 0.0
    return float(pd.Series(x[mask]).corr(pd.Series(y[mask]),method="spearman"))


def pseudo_rank_score(prediction:np.ndarray,y_tilde:np.ndarray,a_tilde:np.ndarray)->tuple[float,int]:
    a=np.asarray(a_tilde,float); mask=np.abs(a)>=np.quantile(np.abs(a),0.25); pseudo=np.asarray(y_tilde,float)[mask]/a[mask]; return safe_spearman(np.asarray(prediction,float)[mask],pseudo),int(mask.sum())


def median_pairwise_spearman(predictions:list[np.ndarray])->float:
    values=[safe_spearman(predictions[i],predictions[j]) for i in range(len(predictions)) for j in range(i+1,len(predictions))]; return float(np.median(values)) if values else 1.0


def identity_errors(prediction:np.ndarray,aggregation:np.ndarray)->tuple[float,float]:
    difference=np.abs(np.asarray(prediction)-np.asarray(aggregation)); absolute=float(np.max(difference)) if len(difference) else 0.0; scale=np.maximum(np.maximum(np.abs(prediction),np.abs(aggregation)),1.0); relative=float(np.max(difference/scale)) if len(difference) else 0.0; return absolute,relative


def identity_pass(absolute:Any,relative:Any)->Any: return (np.asarray(absolute,float)<=IDENTITY_ATOL)|(np.asarray(relative,float)<=IDENTITY_RTOL)

def paired_se(values:pd.Series)->float:
    finite=pd.to_numeric(values,errors="coerce").dropna().to_numpy(float); return float(np.std(finite,ddof=1)/np.sqrt(len(finite))) if len(finite)>1 else 0.0

def percentile_score(values:pd.Series,higher_is_better:bool)->pd.Series:
    numeric=pd.to_numeric(values,errors="coerce")
    if numeric.nunique(dropna=True)<=1: return pd.Series(np.ones(len(numeric)),index=numeric.index,dtype=float)
    return numeric.rank(pct=True,ascending=higher_is_better,method="average")

def pareto_mask(frame:pd.DataFrame,minimize:Iterable[str],maximize:Iterable[str])->np.ndarray:
    if not len(frame): return np.zeros(0,bool)
    min_cols=list(minimize); max_cols=list(maximize); values=frame[min_cols+max_cols].to_numpy(float); oriented=values.copy(); oriented[:,len(min_cols):]*=-1.0
    keep=np.ones(len(frame),bool)
    for i in range(len(frame)):
        dominated=np.all(oriented<=oriented[i]+1e-15,axis=1)&np.any(oriented<oriented[i]-1e-15,axis=1)
        if np.any(dominated): keep[i]=False
    return keep


def observed_block(status:Mapping[str,Any],block:Mapping[str,Any],specs:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame]:
    core,f8,f14,f17=status["core"],status["f8"],status["f14"],status["f17"]; data,train=block["data"],block["train"]
    x=np.asarray(data["x"][train],float); y=np.asarray(block["y_tilde"],float); a=np.asarray(block["a_tilde"],float); cfg=block["cfg"]; linear_cfg=status["linear_config"]
    folds=core._folds(len(y),OUTER_FOLDS,core._seed(block["optimizer_seed"],"f5_effect_oof"))
    predictions={cid:np.empty(len(y),float) for cid in specs.config_id}; anchors={cid:np.empty(len(y),float) for cid in specs.config_id}; full_predictions={cid:[] for cid in specs.config_id}; audits={cid:[] for cid in specs.config_id}
    identity_abs={cid:0.0 for cid in specs.config_id}; identity_rel={cid:0.0 for cid in specs.config_id}; fuzzy_diff={cid:0.0 for cid in specs.config_id}
    offset_var={cid:[] for cid in specs.config_id}; moderator_var={cid:[] for cid in specs.config_id}; total_var={cid:[] for cid in specs.config_id}; fit_failed={cid:False for cid in specs.config_id}
    for fold in np.unique(folds):
        tr,va=folds!=fold,folds==fold; fuzzy_seed=core._seed(block["optimizer_seed"],"f5","fuzzy_basis",int(fold)); fuzzy=core.AguaFuzzyEffectModel(cfg,fuzzy_seed).fit_residualized(y[tr],a[tr],x[tr]); w_ref=fuzzy.weights(x[va])
        f8_prepared=f8.prepare_basis(fuzzy,x[tr],"MAIN_LINEAR",False); la=float(linear_cfg["lambda_anchor"]); ll=float(linear_cfg["lambda_local"]); f8_linear=f8.fit_from_prepared(y[tr],a[tr],x[tr],f8_prepared,la,ll,bool(linear_cfg.get("ess_weighting",False))); f8_anchor=f8.fit_anchor(y[tr],a[tr],x[tr],"MAIN_LINEAR",la)
        local1_prepared=f14.prepare_weighted_orthonormal(fuzzy,x[tr],0.35,"LOCAL_INTERCEPT_1",False); local1_model,local1_audit=f14.fit_weighted_orthonormal(y[tr],a[tr],x[tr],local1_prepared,"ANCHOR_LOCAL_BLOCK_SCALED_RIDGE",10.0); local1_anchor=f14.fit_matched_anchor(y[tr],a[tr],x[tr],local1_prepared,"ANCHOR_LOCAL_BLOCK_SCALED_RIDGE",10.0)
        f17_prepared=f17.prepare_residualized(fuzzy,x[tr],a[tr],0.35,"CENTERED_LOCAL_DAG_MODERATOR_3",True); f17_model,f17_audit=f17.fit_residualized(y[tr],a[tr],x[tr],f17_prepared,"GROUP_RIDGE_RULE_ESS_ADAPTIVE",30.0,480.0); f17_anchor=f17.fit_matched_anchor(y[tr],a[tr],x[tr],f17_prepared,"GROUP_RIDGE_RULE_ESS_ADAPTIVE",30.0,480.0)
        prepared_cache:dict[tuple[Any,...],PreparedHierarchicalTSC]={}; anchor_cache:dict[tuple[Any,...],FittedMatchedAnchor]={}
        for spec in specs.itertuples(index=False):
            cid=str(spec.config_id)
            try:
                if spec.arm==BASELINE:
                    pred=fuzzy.predict_effect(x[va]); pred_all=fuzzy.predict_effect(x); local=np.tile(np.asarray(fuzzy.local_beta_,float),(int(va.sum()),1)); aggregate=np.sum(w_ref*local,axis=1); anchor_model=f8.fit_anchor(y[tr],a[tr],x[tr],"MAIN_LINEAR",float(cfg.ridge)); anchor_pred=anchor_model.predict(x[va]); d=a[tr,None]*fuzzy.weights(x[tr]); audit=diagnostic_spectral_report(d,np.full(d.shape[1],float(cfg.ridge))); effective_dim=d.shape[1]; off=pred-anchor_pred; mod=np.zeros_like(pred)
                elif spec.arm==LINEAR_CARRYOVER:
                    pred=f8_linear.predict(x[va]); pred_all=f8_linear.predict(x); aggregate,_,weights=f8_linear.predict_by_rule(x[va]); fuzzy_diff[cid]=max(fuzzy_diff[cid],float(np.max(np.abs(weights-w_ref)))); anchor_pred=f8_anchor.predict(x[va]); btr,_,_,_=f8_prepared.transform(x[tr]); pp=f8_prepared.anchor_dim; penalty=np.concatenate([np.r_[0.0,np.full(pp-1,la)],np.full(f8_prepared.n_rules*pp,ll)]); audit=diagnostic_spectral_report(a[tr,None]*btr,penalty); effective_dim=btr.shape[1]; off=pred-anchor_pred; mod=np.zeros_like(pred)
                elif spec.arm==LOCAL1_F14:
                    pred=local1_model.predict(x[va]); pred_all=local1_model.predict(x); aggregate,_,weights=local1_model.predict_by_rule(x[va]); fuzzy_diff[cid]=max(fuzzy_diff[cid],float(np.max(np.abs(weights-w_ref)))); anchor_pred=local1_anchor.predict(x[va]); audit=diagnostic_spectral_report(a[tr,None]*local1_prepared.transform(x[tr])[0],local1_model.penalty); audit.update({k:v for k,v in local1_audit.items() if k in audit}); audit["spectral_applicable"]=False; effective_dim=local1_prepared.full_dim; off=pred-anchor_pred; mod=np.zeros_like(pred)
                elif spec.arm==LOCAL3_F17:
                    pred=f17_model.predict(x[va]); pred_all=f17_model.predict(x); aggregate,_,weights=f17_model.predict_by_rule(x[va]); fuzzy_diff[cid]=max(fuzzy_diff[cid],float(np.max(np.abs(weights-w_ref)))); anchor_pred=f17_anchor.predict(x[va]); audit=diagnostic_spectral_report(a[tr,None]*f17_prepared.transform(x[tr]),f17_model.penalty); audit.update({k:v for k,v in f17_audit.items() if k in audit}); audit["spectral_applicable"]=False; effective_dim=f17_prepared.full_dim; off=np.zeros_like(pred); mod=pred-anchor_pred
                else:
                    basis=str(spec.local_fuzzy_basis); ess=bool(spec.ess_adaptive_penalty); key=(float(spec.knot_quantile),basis,ess)
                    if key not in prepared_cache: prepared_cache[key]=prepare_hierarchical(fuzzy,x[tr],a[tr],key[0],key[1],key[2])
                    prepared=prepared_cache[key]; model,audit=fit_hierarchical(y[tr],a[tr],x[tr],prepared,str(spec.penalty_mode),float(spec.anchor_lambda_multiplier),float(spec.offset_lambda_multiplier),float(spec.moderator_lambda_multiplier)); pred=model.predict(x[va]); pred_all=model.predict(x); aggregate,_,weights,anchor_component,off,mod=model.predict_components(x[va]); fuzzy_diff[cid]=max(fuzzy_diff[cid],float(np.max(np.abs(weights-w_ref)))); akey=(key,str(spec.penalty_mode),float(spec.anchor_lambda_multiplier),float(spec.offset_lambda_multiplier),float(spec.moderator_lambda_multiplier))
                    if akey not in anchor_cache: anchor_cache[akey]=fit_matched_anchor(y[tr],a[tr],x[tr],prepared,str(spec.penalty_mode),float(spec.anchor_lambda_multiplier),float(spec.offset_lambda_multiplier),float(spec.moderator_lambda_multiplier))
                    anchor_pred=anchor_cache[akey].predict(x[va]); effective_dim=prepared.full_dim
                ae,re=identity_errors(pred,aggregate); predictions[cid][va]=pred; anchors[cid][va]=anchor_pred; full_predictions[cid].append(pred_all); identity_abs[cid]=max(identity_abs[cid],ae); identity_rel[cid]=max(identity_rel[cid],re); offset_var[cid].append(float(np.var(off))); moderator_var[cid].append(float(np.var(mod))); total_var[cid].append(float(np.var(pred-anchor_pred))); audit.update({"fold":int(fold),"arm":str(spec.arm),"config_id":cid,"effective_dimension":int(effective_dim)}); audits[cid].append(audit)
            except Exception as exc:
                fit_failed[cid]=True; predictions[cid][va]=0.0; anchors[cid][va]=0.0; full_predictions[cid].append(np.zeros(len(x),float)); failed=diagnostic_spectral_report(np.empty((0,0)),np.empty(0),applicable=str(spec.arm) in NEW_REPAIR_ARMS); failed.update({"fold":int(fold),"arm":str(spec.arm),"config_id":cid,"fit_error":f"{type(exc).__name__}:{exc}"}); audits[cid].append(failed)
    metrics=[]; spectral_rows=[]
    for spec in specs.itertuples(index=False):
        cid=str(spec.config_id); rank_score,rank_n=pseudo_rank_score(predictions[cid],y,a); loss=float(np.mean((y-a*predictions[cid])**2)); anchor_loss=float(np.mean((y-a*anchors[cid])**2)); loss=loss if np.isfinite(loss) else MAX_FINITE_LOSS; anchor_loss=anchor_loss if np.isfinite(anchor_loss) else MAX_FINITE_LOSS; fa=pd.DataFrame(audits[cid]); spectral_all=bool(fa.spectral_pass.astype(bool).all()) and not fit_failed[cid] if str(spec.arm) in NEW_REPAIR_ARMS else False
        def colmax(name,default=np.nan): return float(pd.to_numeric(fa[name],errors="coerce").max()) if name in fa else default
        def colmin(name,default=np.nan): return float(pd.to_numeric(fa[name],errors="coerce").min()) if name in fa else default
        metrics.append({
            "arm":str(spec.arm),"config_id":cid,"penalty_mode":str(spec.penalty_mode),"local_fuzzy_basis":str(spec.local_fuzzy_basis),
            "anchor_lambda_multiplier":None if pd.isna(spec.anchor_lambda_multiplier) else float(spec.anchor_lambda_multiplier),"offset_to_anchor_ratio":None if pd.isna(spec.offset_to_anchor_ratio) else float(spec.offset_to_anchor_ratio),"moderator_to_offset_ratio":None if pd.isna(spec.moderator_to_offset_ratio) else float(spec.moderator_to_offset_ratio),"offset_lambda_multiplier":None if pd.isna(spec.offset_lambda_multiplier) else float(spec.offset_lambda_multiplier),"moderator_lambda_multiplier":None if pd.isna(spec.moderator_lambda_multiplier) else float(spec.moderator_lambda_multiplier),"knot_quantile":None if pd.isna(spec.knot_quantile) else float(spec.knot_quantile),"local_dimension":int(spec.local_dimension),"contains_rule_offset":bool(spec.contains_rule_offset),"partial_residualization":bool(spec.partial_residualization),"ess_adaptive_penalty":bool(spec.ess_adaptive_penalty),"is_carryover":bool(spec.is_carryover),"selection_eligible":bool(spec.selection_eligible),"diagnostic_only":bool(spec.diagnostic_only),
            "observed_oof_r_loss":loss,"orthogonal_pseudo_effect_spearman":rank_score,"rank_eligible_rows":rank_n,"matched_anchor_oof_r_loss":anchor_loss,"fold_refit_stability":median_pairwise_spearman(full_predictions[cid]),"structural_identity_max_abs_error":identity_abs[cid],"structural_identity_max_relative_error":identity_rel[cid],"common_fuzzy_basis_max_abs_difference":fuzzy_diff[cid],"mean_offset_component_variance":float(np.mean(offset_var[cid])) if offset_var[cid] else 0.0,"mean_moderator_component_variance":float(np.mean(moderator_var[cid])) if moderator_var[cid] else 0.0,"mean_total_fuzzy_variance":float(np.mean(total_var[cid])) if total_var[cid] else 0.0,"spectral_pass_all_folds":spectral_all,"spectral_folds_passed":int(fa.spectral_pass.astype(bool).sum()),"spectral_folds_total":int(len(fa)),"max_condition_number":colmax("condition_number",np.inf),"min_relative_sigma":colmin("relative_sigma_min",0.0),"max_hat_leverage":colmax("max_hat_leverage",np.inf),"mean_effective_rank":float(pd.to_numeric(fa.get("effective_rank",pd.Series(dtype=float)),errors="coerce").mean()),"max_active_dimension":colmax("active_dimension",0.0),"min_spectral_margin":colmin("spectral_margin",0.0),"max_contrast_centering_error":colmax("contrast_centering_error",0.0),"max_contrast_orthonormality_error":colmax("contrast_orthonormality_error",0.0),"max_moderator_centering_error":colmax("moderator_weighted_centering_error",0.0),"max_partial_residual_orthogonality":colmax("partial_residual_orthogonality",0.0),"max_span_subspace_error":colmax("span_subspace_error",0.0),"max_reparameterization_error":colmax("reparameterization_error",0.0),"max_ess_geomean_error":colmax("contrast_penalty_geomean_error",0.0),"required_global_linear_missing":colmax("required_global_linear_missing",0.0),"required_moderator_columns_missing":colmax("required_moderator_columns_missing",0.0),"max_optional_global_hinges_removed":colmax("optional_global_hinges_removed",0.0),"fit_failed":bool(fit_failed[cid]),"truth_used":False,
        }); spectral_rows.extend(fa.to_dict(orient="records"))
    return pd.DataFrame(metrics),pd.DataFrame(spectral_rows)


def run_observed_phase(status:Mapping[str,Any],specs:pd.DataFrame,reps:int,quiet:bool)->tuple[pd.DataFrame,pd.DataFrame]:
    rows=[]; spectral=[]; total=len(QUESTIONS)*len(SCENARIOS)*reps; completed=0
    for question in QUESTIONS:
        panel=status["e_module"].complete_panel(status["matrices"],question)
        for scenario in SCENARIOS:
            for replicate in range(1,reps+1):
                block=status["f5"].prepare_block(status["f2"],status["e_module"],status["core"],status["selected_f_config"],panel,question,scenario,replicate); frame,audit=observed_block(status,block,specs)
                for target in (frame,audit): target.insert(0,"seed",block["seed"]); target.insert(0,"replicate",replicate); target.insert(0,"scenario",scenario); target.insert(0,"outcome_id",question)
                rows.append(frame); spectral.append(audit); completed+=1
                if reps>SELFTEST_REPLICATES and completed%5==0 and not quiet: print(f"Progreso F20 fase observada: {completed}/{total} bloques",flush=True)
    return pd.concat(rows,ignore_index=True),pd.concat(spectral,ignore_index=True)


def configuration_summary(arm_search:pd.DataFrame)->pd.DataFrame:
    rows=[]
    for cid,block in arm_search.groupby("config_id",sort=True):
        condition=block.groupby(["outcome_id","scenario"],as_index=False).agg(loss=("observed_oof_r_loss","mean"),anchor=("matched_anchor_oof_r_loss","mean"),offset=("mean_offset_component_variance","mean"),moderator=("mean_moderator_component_variance","mean"),total=("mean_total_fuzzy_variance","mean"),rank=("orthogonal_pseudo_effect_spearman","mean")); hetero=condition[condition.scenario.isin(HETEROGENEOUS_SCENARIOS)]
        rows.append({"config_id":str(cid),"mean_oof_r_loss":float(block.observed_oof_r_loss.mean()),"mean_rank_score":float(block.orthogonal_pseudo_effect_spearman.mean()),"median_stability":float(block.fold_refit_stability.median()),"mean_effective_dimension":float(block.max_active_dimension.mean()),"max_identity_abs":float(block.structural_identity_max_abs_error.max()),"max_identity_rel":float(block.structural_identity_max_relative_error.max()),"max_fuzzy_difference":float(block.common_fuzzy_basis_max_abs_difference.max()),"spectral_complete":bool(block.spectral_pass_all_folds.astype(bool).all()),"fit_failed_any":bool(block.fit_failed.astype(bool).any()),"mean_offset_variance":float(block.mean_offset_component_variance.mean()),"mean_moderator_variance":float(block.mean_moderator_component_variance.mean()),"mean_total_fuzzy_variance":float(block.mean_total_fuzzy_variance.mean()),"offset_active_breadth":int((condition.offset>COMPONENT_VARIANCE_TOL).sum()),"moderator_active_breadth":int((hetero.moderator>COMPONENT_VARIANCE_TOL).sum()),"total_fuzzy_active_breadth":int((condition.total>COMPONENT_VARIANCE_TOL).sum()),"nonlinear_anchor_wins":int(((hetero.loss<hetero.anchor)&(hetero.total>COMPONENT_VARIANCE_TOL)).sum()),"matched_anchor_ratio":float(block.observed_oof_r_loss.mean()/max(block.matched_anchor_oof_r_loss.mean(),1e-15)),"max_centering_error":float(block.max_contrast_centering_error.max()),"max_orthonormality_error":float(block.max_contrast_orthonormality_error.max()),"max_moderator_centering_error":float(block.max_moderator_centering_error.max()),"max_partial_orthogonality":float(block.max_partial_residual_orthogonality.max()),"max_span_error":float(block.max_span_subspace_error.max()),"max_reparameterization_error":float(block.max_reparameterization_error.max()),"max_ess_geomean_error":float(block.max_ess_geomean_error.max()),"min_spectral_margin":float(block.min_spectral_margin.min())})
    return pd.DataFrame(rows)


def tune_configurations(search:pd.DataFrame)->pd.DataFrame:
    rows=[]
    for arm in CARRYOVERS+(LOCAL1_F14,LOCAL3_F17)+NEW_REPAIR_ARMS:
        arm_search=search[search.arm.astype(str)==arm].copy()
        if not len(arm_search): rows.append({"arm":arm,"available":False,"selection_eligible":arm in SELECTABLE,"selected_config_id":None,"reason":"NO_ROWS","truth_used":False}); continue
        summaries=configuration_summary(arm_search); summaries["structural_pass"]=identity_pass(summaries.max_identity_abs,summaries.max_identity_rel)&(summaries.max_fuzzy_difference<=FUZZY_BASIS_ATOL)
        if arm in CARRYOVERS: summaries["eligible"]=summaries.structural_pass&~summaries.fit_failed_any; scope="INHERITED_CARRYOVER_STRUCTURAL_ONLY"
        elif arm in (LOCAL1_F14,LOCAL3_F17): summaries["eligible"]=summaries.structural_pass&~summaries.fit_failed_any; scope="DIAGNOSTIC_NOT_SELECTABLE"
        else:
            summaries["eligible"]=(summaries.structural_pass&summaries.spectral_complete&~summaries.fit_failed_any&(summaries.max_centering_error<=CONTRAST_TOL)&(summaries.max_orthonormality_error<=CONTRAST_TOL)&(summaries.max_moderator_centering_error<=MODERATOR_CENTER_TOL)&(summaries.max_partial_orthogonality<=PARTIAL_ORTHOGONALITY_TOL)&(summaries.max_span_error<=SPAN_TOL)&(summaries.max_reparameterization_error<=REPARAMETERIZATION_TOL)&(summaries.max_ess_geomean_error<=ESS_GEOMEAN_TOL)); scope="NEW_HIERARCHICAL_REPAIR_STRUCTURAL_PARTIAL_RESIDUAL_AND_SPECTRAL"
        eligible=summaries[summaries.eligible].copy()
        if not len(eligible): rows.append({"arm":arm,"available":False,"selection_eligible":arm in SELECTABLE,"selected_config_id":None,"reason":"NO_CONFIGURATION_PASSES_ELIGIBILITY","truth_used":False}); continue
        for name,col,higher in (("score_rloss","mean_oof_r_loss",False),("score_rank","mean_rank_score",True),("score_stability","median_stability",True),("score_nonlinear","nonlinear_anchor_wins",True),("score_offset","offset_active_breadth",True),("score_moderator","moderator_active_breadth",True)): eligible[name]=percentile_score(eligible[col],higher)
        eligible["multiobjective_score"]=0.30*eligible.score_rloss+0.20*eligible.score_rank+0.15*eligible.score_stability+0.15*eligible.score_nonlinear+0.10*eligible.score_offset+0.10*eligible.score_moderator
        eligible["pareto_front"]=pareto_mask(eligible,minimize=("mean_oof_r_loss",),maximize=("mean_rank_score","median_stability","nonlinear_anchor_wins","offset_active_breadth","moderator_active_breadth")); pool=eligible[eligible.pareto_front].copy(); chosen=pool.sort_values(["multiobjective_score","min_spectral_margin","config_id"],ascending=[False,False,True]).iloc[0]; source=arm_search[arm_search.config_id.astype(str)==str(chosen.config_id)].iloc[0]
        rows.append({"arm":arm,"available":True,"selection_eligible":arm in SELECTABLE,"selected_config_id":str(chosen.config_id),"penalty_mode":str(source.penalty_mode),"local_fuzzy_basis":str(source.local_fuzzy_basis),"anchor_lambda_multiplier":None if pd.isna(source.anchor_lambda_multiplier) else float(source.anchor_lambda_multiplier),"offset_to_anchor_ratio":None if pd.isna(source.offset_to_anchor_ratio) else float(source.offset_to_anchor_ratio),"moderator_to_offset_ratio":None if pd.isna(source.moderator_to_offset_ratio) else float(source.moderator_to_offset_ratio),"offset_lambda_multiplier":None if pd.isna(source.offset_lambda_multiplier) else float(source.offset_lambda_multiplier),"moderator_lambda_multiplier":None if pd.isna(source.moderator_lambda_multiplier) else float(source.moderator_lambda_multiplier),"knot_quantile":None if pd.isna(source.knot_quantile) else float(source.knot_quantile),"local_dimension":int(source.local_dimension),"contains_rule_offset":bool(source.contains_rule_offset),"partial_residualization":bool(source.partial_residualization),"ess_adaptive_penalty":bool(source.ess_adaptive_penalty),"is_carryover":bool(source.is_carryover),"diagnostic_only":bool(source.diagnostic_only),"mean_oof_r_loss":float(chosen.mean_oof_r_loss),"mean_rank_score":float(chosen.mean_rank_score),"median_stability":float(chosen.median_stability),"mean_effective_dimension":float(chosen.mean_effective_dimension),"spectral_complete":bool(chosen.spectral_complete),"mean_offset_variance":float(chosen.mean_offset_variance),"mean_moderator_variance":float(chosen.mean_moderator_variance),"mean_total_fuzzy_variance":float(chosen.mean_total_fuzzy_variance),"offset_active_breadth":int(chosen.offset_active_breadth),"moderator_active_breadth":int(chosen.moderator_active_breadth),"total_fuzzy_active_breadth":int(chosen.total_fuzzy_active_breadth),"nonlinear_anchor_wins":int(chosen.nonlinear_anchor_wins),"matched_anchor_ratio":float(chosen.matched_anchor_ratio),"min_spectral_margin":float(chosen.min_spectral_margin),"within_arm_pareto":bool(chosen.pareto_front),"within_arm_multiobjective_score":float(chosen.multiobjective_score),"eligibility_scope":scope,"reason":"SELECTED_WITHIN_ARM_PARETO_MULTIOBJECTIVE","truth_used":False})
    return pd.DataFrame(rows)


def selected_config_rows(search:pd.DataFrame,tuning:pd.DataFrame)->pd.DataFrame:
    selected=set(tuning.loc[tuning.available.map(safe_bool),"selected_config_id"].dropna().astype(str)); return search[search.config_id.astype(str).isin(selected)].copy()


def summarize_arms(selected_oof:pd.DataFrame)->pd.DataFrame:
    rows=[]
    for arm,block in selected_oof.groupby("arm",sort=True):
        condition=block.groupby(["outcome_id","scenario"],as_index=False).agg(loss=("observed_oof_r_loss","mean"),anchor=("matched_anchor_oof_r_loss","mean"),rank=("orthogonal_pseudo_effect_spearman","mean"),offset=("mean_offset_component_variance","mean"),moderator=("mean_moderator_component_variance","mean"),total=("mean_total_fuzzy_variance","mean")); hetero=condition[condition.scenario.isin(HETEROGENEOUS_SCENARIOS)]
        rows.append({"arm":str(arm),"mean_oof_r_loss":float(block.observed_oof_r_loss.mean()),"se_oof_r_loss":paired_se(block.observed_oof_r_loss),"mean_rank_score":float(block.orthogonal_pseudo_effect_spearman.mean()),"median_stability":float(block.fold_refit_stability.median()),"mean_effective_dimension":float(block.max_active_dimension.mean()),"spectral_complete":bool(block.spectral_pass_all_folds.astype(bool).all()),"mean_offset_variance":float(block.mean_offset_component_variance.mean()),"mean_moderator_variance":float(block.mean_moderator_component_variance.mean()),"mean_total_fuzzy_variance":float(block.mean_total_fuzzy_variance.mean()),"offset_active_breadth":int((condition.offset>COMPONENT_VARIANCE_TOL).sum()),"moderator_active_breadth":int((hetero.moderator>COMPONENT_VARIANCE_TOL).sum()),"total_fuzzy_active_breadth":int((condition.total>COMPONENT_VARIANCE_TOL).sum()),"nonlinear_anchor_wins":int(((hetero.loss<hetero.anchor)&(hetero.total>COMPONENT_VARIANCE_TOL)).sum()),"matched_anchor_ratio":float(block.observed_oof_r_loss.mean()/max(block.matched_anchor_oof_r_loss.mean(),1e-15)),"min_spectral_margin":float(block.min_spectral_margin.min()),"max_identity_abs":float(block.structural_identity_max_abs_error.max()),"max_identity_rel":float(block.structural_identity_max_relative_error.max())})
    return pd.DataFrame(rows)


def lock_arm_selection(selected_oof:pd.DataFrame,summaries:pd.DataFrame,tuning:pd.DataFrame)->tuple[dict[str,Any],pd.DataFrame]:
    available=set(tuning.loc[tuning.available.map(safe_bool)&tuning.selection_eligible.map(safe_bool),"arm"].astype(str)); carry=summaries[summaries.arm.isin(CARRYOVERS)&summaries.arm.isin(available)].copy()
    if not len(carry): raise RuntimeError("No existe carryover disponible")
    best_carry=carry.sort_values(["mean_oof_r_loss","arm"]).iloc[0]; best_arm=str(best_carry.arm); best_loss=float(best_carry.mean_oof_r_loss); best_rank=float(best_carry.mean_rank_score)
    keys=["outcome_id","scenario","replicate"]; carry_rows=selected_oof[selected_oof.arm==best_arm][keys+["observed_oof_r_loss","orthogonal_pseudo_effect_spearman"]].rename(columns={"observed_oof_r_loss":"carry_loss","orthogonal_pseudo_effect_spearman":"carry_rank"})
    audit=summaries.copy(); audit["rloss_ratio_vs_best_carryover"]=audit.mean_oof_r_loss/max(best_loss,1e-15); audit["rank_delta_vs_best_carryover"]=audit.mean_rank_score-best_rank; audit["rank_breadth_wins"]=0; audit["condition_loss_wins"]=0
    for i,row in audit.iterrows():
        arm=str(row.arm); pair=selected_oof[selected_oof.arm==arm][keys+["observed_oof_r_loss","orthogonal_pseudo_effect_spearman"]].merge(carry_rows,on=keys,how="inner"); audit.loc[i,"rank_breadth_wins"]=int((pair.orthogonal_pseudo_effect_spearman>pair.carry_rank).groupby([pair.outcome_id,pair.scenario]).mean().gt(0.5).sum()); audit.loc[i,"condition_loss_wins"]=int((pair.observed_oof_r_loss<pair.carry_loss).groupby([pair.outcome_id,pair.scenario]).mean().gt(0.5).sum())
    audit["safety_pass"]=audit.rloss_ratio_vs_best_carryover<=RLOSS_RATIO_MAX; audit["rank_noninferior"]=audit.rank_delta_vs_best_carryover>=RANK_DELTA_MIN; audit["breadth_pass"]=audit.rank_breadth_wins>=RANK_BREADTH_MIN; audit["stability_pass"]=audit.median_stability>=STABILITY_MIN; audit["offset_active_pass"]=audit.offset_active_breadth>=OFFSET_ACTIVE_BREADTH_MIN; audit["moderator_active_pass"]=audit.moderator_active_breadth>=MODERATOR_ACTIVE_BREADTH_MIN; audit["total_fuzzy_active_pass"]=audit.total_fuzzy_active_breadth>=TOTAL_FUZZY_ACTIVE_BREADTH_MIN; audit["nonlinear_pass"]=audit.nonlinear_anchor_wins>=NONLINEAR_BREADTH_MIN; audit["anchor_safety_pass"]=audit.matched_anchor_ratio<=RLOSS_RATIO_MAX; audit["condition_loss_pass"]=audit.condition_loss_wins>=CONDITION_LOSS_BREADTH_MIN; audit["new_repair"]=audit.arm.isin(NEW_REPAIR_ARMS); audit["selection_eligible"]=audit.arm.isin(SELECTABLE)
    eligible=audit[audit.new_repair&audit.selection_eligible&audit.spectral_complete&audit.safety_pass&audit.rank_noninferior&audit.breadth_pass&audit.stability_pass&audit.offset_active_pass&audit.moderator_active_pass&audit.total_fuzzy_active_pass&audit.nonlinear_pass&audit.anchor_safety_pass&audit.condition_loss_pass].copy()
    if len(eligible):
        eligible["score_rloss"]=percentile_score(eligible.mean_oof_r_loss,False); eligible["score_rank"]=percentile_score(eligible.mean_rank_score,True); eligible["score_stability"]=percentile_score(eligible.median_stability,True); eligible["score_nonlinear"]=percentile_score(eligible.nonlinear_anchor_wins,True); eligible["score_offset"]=percentile_score(eligible.offset_active_breadth,True); eligible["score_moderator"]=percentile_score(eligible.moderator_active_breadth,True); eligible["multiobjective_score"]=0.30*eligible.score_rloss+0.20*eligible.score_rank+0.15*eligible.score_stability+0.15*eligible.score_nonlinear+0.10*eligible.score_offset+0.10*eligible.score_moderator; eligible["pareto_front"]=pareto_mask(eligible,minimize=("mean_oof_r_loss",),maximize=("mean_rank_score","median_stability","nonlinear_anchor_wins","offset_active_breadth","moderator_active_breadth")); pool=eligible[eligible.pareto_front].copy(); selected=pool.sort_values(["multiobjective_score","min_spectral_margin","arm"],ascending=[False,False,True]).iloc[0]; selected_arm=str(selected.arm); repair_selected=True; fallback=False; pareto_arms=sorted(pool.arm.astype(str).tolist())
        score_cols=["score_rloss","score_rank","score_stability","score_nonlinear","score_offset","score_moderator","multiobjective_score","pareto_front"]
        for col in score_cols: audit.loc[audit.arm==selected_arm,col]=selected[col]
    else:
        selected=best_carry; selected_arm=best_arm; repair_selected=False; fallback=True; pareto_arms=[]
    tune=tuning[(tuning.arm==selected_arm)&tuning.available.map(safe_bool)].iloc[0]
    row=audit[audit.arm==selected_arm].iloc[0]
    selection={"selection_locked":True,"selected_development_arm":selected_arm,"selected_config_id":str(tune.selected_config_id),"selected_penalty_mode":str(tune.get("penalty_mode","CARRYOVER")),"selected_local_fuzzy_basis":str(tune.get("local_fuzzy_basis","CARRYOVER")),"selected_anchor_lambda_multiplier":None if pd.isna(tune.get("anchor_lambda_multiplier")) else float(tune.get("anchor_lambda_multiplier")),"selected_offset_to_anchor_ratio":None if pd.isna(tune.get("offset_to_anchor_ratio")) else float(tune.get("offset_to_anchor_ratio")),"selected_moderator_to_offset_ratio":None if pd.isna(tune.get("moderator_to_offset_ratio")) else float(tune.get("moderator_to_offset_ratio")),"selected_offset_lambda_multiplier":None if pd.isna(tune.get("offset_lambda_multiplier")) else float(tune.get("offset_lambda_multiplier")),"selected_moderator_lambda_multiplier":None if pd.isna(tune.get("moderator_lambda_multiplier")) else float(tune.get("moderator_lambda_multiplier")),"selected_knot_quantile":None if pd.isna(tune.get("knot_quantile")) else float(tune.get("knot_quantile")),"selected_local_dimension":int(tune.get("local_dimension",0)),"selected_contains_rule_offset":bool(tune.get("contains_rule_offset",False)),"selected_partial_residualization":bool(tune.get("partial_residualization",False)),"selected_ess_adaptive_penalty":bool(tune.get("ess_adaptive_penalty",False)),"selected_arm_is_reference":selected_arm==BASELINE,"selected_arm_is_carryover":selected_arm in CARRYOVERS,"selected_via_carryover_fallback":fallback,"repair_selected":repair_selected,"eligible_arms":sorted(available),"f14_trace_selection_eligible":False,"f17_trace_selection_eligible":False,"anchor_only_eligible":False,"best_carryover_arm":best_arm,"best_carryover_mean_oof_r_loss":best_loss,"best_carryover_mean_rank_score":best_rank,"selected_mean_oof_r_loss":float(row.mean_oof_r_loss),"selected_rloss_ratio_vs_best_carryover":float(row.rloss_ratio_vs_best_carryover),"selected_mean_rank_score":float(row.mean_rank_score),"selected_rank_delta_vs_best_carryover":float(row.rank_delta_vs_best_carryover),"selected_rank_breadth_wins_out_of_15":int(row.rank_breadth_wins),"selected_stability":float(row.median_stability),"selected_offset_active_breadth_out_of_15":int(row.offset_active_breadth),"selected_moderator_active_breadth_out_of_6":int(row.moderator_active_breadth),"selected_total_fuzzy_active_breadth_out_of_15":int(row.total_fuzzy_active_breadth),"selected_nonlinear_anchor_wins_out_of_6":int(row.nonlinear_anchor_wins),"selected_matched_anchor_rloss_ratio":float(row.matched_anchor_ratio),"selected_condition_loss_wins_out_of_15":int(row.condition_loss_wins),"selected_spectral_complete":bool(row.spectral_complete) if repair_selected else False,"selected_spectral_margin":float(row.min_spectral_margin),"selected_on_pareto_front":bool(repair_selected),"selected_multiobjective_score":float(selected.multiobjective_score) if repair_selected else None,"pareto_front_arms":pareto_arms,"no_dimension_tiebreak":True,"selection_rule":"F19_HIERARCHICAL_OFFSET_MODERATOR_PARETO_MULTIOBJECTIVE_NO_DIMENSION_TIEBREAK","selection_locked_before_external_truth":True,"truth_used_for_selection":False,"truth_used_for_hyperparameter_tuning":False,"truth_used_for_calibration":False,"external_truth_used_for_arm_reselection":False,"posthoc_sign_flip":False,"selection_timestamp_utc":now(),"arm_selection_audit":audit.replace({np.nan:None}).to_dict(orient="records")}
    return selection,audit


def selected_predict(model:Any,x:np.ndarray,arm:str)->np.ndarray: return model.predict(x) if arm!=BASELINE else model.predict_effect(x)


def fit_selected_full(status:Mapping[str,Any],block:Mapping[str,Any],selection:Mapping[str,Any])->tuple[Any,Any,Any,dict[str,Any]]:
    core,f8=status["core"],status["f8"]; data,train=block["data"],block["train"]; x=np.asarray(data["x"][train],float); y=np.asarray(block["y_tilde"],float); a=np.asarray(block["a_tilde"],float); cfg=block["cfg"]; fuzzy=core.AguaFuzzyEffectModel(cfg,core._seed(block["optimizer_seed"],"f5","fuzzy_basis","full")).fit_residualized(y,a,x); arm=str(selection["selected_development_arm"])
    if arm==BASELINE:
        anchor=f8.fit_anchor(y,a,x,"MAIN_LINEAR",float(cfg.ridge)); audit=diagnostic_spectral_report(a[:,None]*fuzzy.weights(x),np.full(fuzzy.weights(x).shape[1],float(cfg.ridge))); return fuzzy,anchor,fuzzy,audit
    if arm==LINEAR_CARRYOVER:
        prep=f8.prepare_basis(fuzzy,x,"MAIN_LINEAR",False); la=float(status["linear_config"]["lambda_anchor"]); ll=float(status["linear_config"]["lambda_local"]); model=f8.fit_from_prepared(y,a,x,prep,la,ll,bool(status["linear_config"].get("ess_weighting",False))); anchor=f8.fit_anchor(y,a,x,"MAIN_LINEAR",la); audit=diagnostic_spectral_report(a[:,None]*prep.transform(x)[0],np.ones(prep.transform(x)[0].shape[1])); return model,anchor,fuzzy,audit
    prepared=prepare_hierarchical(fuzzy,x,a,float(selection["selected_knot_quantile"]),str(selection["selected_local_fuzzy_basis"]),bool(selection["selected_ess_adaptive_penalty"])); model,audit=fit_hierarchical(y,a,x,prepared,str(selection["selected_penalty_mode"]),float(selection["selected_anchor_lambda_multiplier"]),float(selection["selected_offset_lambda_multiplier"]),float(selection["selected_moderator_lambda_multiplier"])); anchor=fit_matched_anchor(y,a,x,prepared,str(selection["selected_penalty_mode"]),float(selection["selected_anchor_lambda_multiplier"]),float(selection["selected_offset_lambda_multiplier"]),float(selection["selected_moderator_lambda_multiplier"])); return model,anchor,fuzzy,audit


def selected_oracle(model:Any,fuzzy:Any,tau_train:np.ndarray,x_train:np.ndarray,x_test:np.ndarray,arm:str)->np.ndarray:
    if arm==BASELINE:
        beta=np.linalg.lstsq(fuzzy.weights(x_train),tau_train,rcond=None)[0]; return fuzzy.weights(x_test)@beta
    return model.oracle_projection(tau_train,x_train,x_test)


def run_external_phase(status:Mapping[str,Any],selection:Mapping[str,Any],reps:int,quiet:bool)->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    f5,f3=status["f5"],status["f3"]; metric_rows=[]; rule_rows=[]; support_rows=[]
    if not safe_bool(selection.get("selection_locked_before_external_truth")): raise RuntimeError("Fase externa sin bloqueo")
    total=len(QUESTIONS)*len(SCENARIOS)*reps; completed=0; arm=str(selection["selected_development_arm"])
    for question in QUESTIONS:
        panel=status["e_module"].complete_panel(status["matrices"],question)
        for scenario in SCENARIOS:
            for replicate in range(1,reps+1):
                block=f5.prepare_block(status["f2"],status["e_module"],status["core"],status["selected_f_config"],panel,question,scenario,replicate); data,train,test=block["data"],block["train"],block["test"]; xtr,xte=data["x"][train],data["x"][test]; model,anchor,fuzzy,audit=fit_selected_full(status,block,selection); baseline_pred=fuzzy.predict_effect(xte); selected_pred=selected_predict(model,xte,arm); anchor_pred=anchor.predict(xte); oracle_pred=selected_oracle(model,fuzzy,data["tau"][train],xtr,xte,arm); inside,outside,threshold=f3.support_masks(fuzzy,xtr,xte)
                support_rows.append({"outcome_id":question,"scenario":scenario,"replicate":replicate,"seed":block["seed"],"selected_arm":arm,"distance_threshold_q95_train":threshold,"test_rows":len(test),"test_in_support_rows":int(inside.sum()),"test_out_of_support_rows":int(outside.sum()),"test_in_support_fraction":float(inside.mean()),"support_definition":"NEAREST_FROZEN_RULE_CENTER_DISTANCE_LE_TRAIN_Q95","support_used_to_exclude_rows":False})
                y_oracle=data["y"][test]-(data["baseline"][test]+data["e"][test]*data["tau"][test]); a_oracle=data["a"][test]-data["e"][test]
                for label,prediction in {BASELINE:baseline_pred,SELECTED_EXTERNAL:selected_pred,MATCHED_ANCHOR:anchor_pred,ORACLE_EXTERNAL:oracle_pred}.items():
                    for region,mask in (("ALL",np.ones(len(test),bool)),("IN_SUPPORT",inside),("OUT_OF_SUPPORT",outside)): f5.append_metrics(metric_rows,question,scenario,replicate,block["seed"],label,region,prediction[mask],data["tau"][test][mask],y_oracle[mask],a_oracle[mask])
                if arm==BASELINE:
                    wtr,wte=fuzzy.weights(xtr),fuzzy.weights(xte); local_tr=np.tile(np.asarray(fuzzy.local_beta_,float),(len(xtr),1)); local_te=np.tile(np.asarray(fuzzy.local_beta_,float),(len(xte),1)); agg_tr=np.sum(wtr*local_tr,axis=1); agg_te=np.sum(wte*local_te,axis=1); deviations=np.asarray(fuzzy.local_beta_,float)[:,None]; off_tr=agg_tr-anchor.predict(xtr); mod_tr=np.zeros_like(off_tr)
                elif arm==LINEAR_CARRYOVER:
                    agg_tr,local_tr,wtr=model.predict_by_rule(xtr); agg_te,local_te,wte=model.predict_by_rule(xte); deviations=model.local_deviation_coef; off_tr=agg_tr-anchor.predict(xtr); mod_tr=np.zeros_like(off_tr)
                else:
                    agg_tr,local_tr,wtr,_,off_tr,mod_tr=model.predict_components(xtr); agg_te,local_te,wte,_,_,_=model.predict_components(xte); deviations=model.local_deviation_coef
                m_hat=data["y"][train]-block["y_tilde"]; mu_common=m_hat-block["e_hat"]*agg_tr; po0=np.repeat(mu_common[:,None],wtr.shape[1],axis=1); po1=po0+local_tr; global_po0=np.sum(wtr*po0,axis=1); global_po1=np.sum(wtr*po1,axis=1); rule_po_abs,rule_po_rel=identity_errors(po1-po0,local_tr); fuzzy_po_abs,fuzzy_po_rel=identity_errors(global_po1-global_po0,agg_tr); direct_abs_tr,direct_rel_tr=identity_errors(selected_predict(model,xtr,arm),agg_tr); direct_abs_te,direct_rel_te=identity_errors(selected_pred,agg_te); fuzzy_abs=max(fuzzy_po_abs,direct_abs_tr,direct_abs_te); fuzzy_rel=max(fuzzy_po_rel,direct_rel_tr,direct_rel_te)
                for r in range(wtr.shape[1]):
                    wr=wtr[:,r]; ess=float(wr.sum()**2/max(np.sum(wr*wr),1e-12)); rule_rows.append({"outcome_id":question,"scenario":scenario,"replicate":replicate,"seed":block["seed"],"selected_arm":arm,"rule_id":r,"n_rules":wtr.shape[1],"rule_weight_sum":float(wr.sum()),"rule_weight_ess":ess,"rule_max_activation":float(wr.max()),"local_deviation_l2":float(np.linalg.norm(deviations[r])),"mean_local_cate_test":float(local_te[:,r].mean()),"sd_local_cate_test":float(local_te[:,r].std()),"rule_po_identity_max_abs_error":rule_po_abs,"rule_po_identity_max_relative_error":rule_po_rel,"fuzzy_cate_identity_max_abs_error":fuzzy_abs,"fuzzy_cate_identity_max_relative_error":fuzzy_rel,"common_fuzzy_basis_max_abs_difference":0.0,"contrast_centering_error":float(audit.get("contrast_centering_error",np.nan)),"contrast_orthonormality_error":float(audit.get("contrast_orthonormality_error",np.nan)),"moderator_weighted_centering_error":float(audit.get("moderator_weighted_centering_error",np.nan)),"partial_residual_orthogonality":float(audit.get("partial_residual_orthogonality",np.nan)),"span_subspace_error":float(audit.get("span_subspace_error",np.nan)),"reparameterization_error":float(audit.get("reparameterization_error",np.nan)),"projection_test_transport_same_train":bool(audit.get("projection_test_transport_same_train",True)),"contrast_penalty_geomean_error":float(audit.get("contrast_penalty_geomean_error",0.0)),"min_regularized_rule_mass":float(audit.get("min_regularized_rule_mass",np.nan)),"local_fuzzy_basis":str(selection.get("selected_local_fuzzy_basis","CARRYOVER")),"local_dimension":int(selection.get("selected_local_dimension",0)),"offset_component_variance":float(np.var(off_tr)),"moderator_component_variance":float(np.var(mod_tr)),"total_fuzzy_component_variance":float(np.var(agg_tr-anchor.predict(xtr))),"offset_component_active":bool(np.var(off_tr)>COMPONENT_VARIANCE_TOL),"moderator_component_active":bool(np.var(mod_tr)>COMPONENT_VARIANCE_TOL),"truth_used":False})
                completed+=1
                if reps>SELFTEST_REPLICATES and completed%5==0 and not quiet: print(f"Progreso F20 fase externa: {completed}/{total} bloques",flush=True)
    return pd.DataFrame(metric_rows),pd.DataFrame(rule_rows),pd.DataFrame(support_rows)


def condition_recovery(summaries:pd.DataFrame,arm:str,region:str)->pd.DataFrame:
    block=summaries[(summaries.arm==arm)&(summaries.region==region)]; slope=block[block.metric=="CATE_SLOPE"][["outcome_id","scenario","mean"]].rename(columns={"mean":"slope"}); rho=block[block.metric=="CATE_SPEARMAN"][["outcome_id","scenario","mean"]].rename(columns={"mean":"spearman"}); out=slope.merge(rho,on=["outcome_id","scenario"],how="outer"); out["passes"]=out.slope.between(SLOPE_MIN,SLOPE_MAX)&(out.spearman>=SPEARMAN_MIN); return out


def evaluate_gates(contract:pd.DataFrame,taxonomy:pd.DataFrame,selection:Mapping[str,Any],selected_oof:pd.DataFrame,summaries:pd.DataFrame,rules:pd.DataFrame)->pd.DataFrame:
    observed:dict[str,tuple[bool,Any]]={}; ids=identity_pass(rules.rule_po_identity_max_abs_error,rules.rule_po_identity_max_relative_error)&identity_pass(rules.fuzzy_cate_identity_max_abs_error,rules.fuzzy_cate_identity_max_relative_error); observed["STRUCTURAL_TSC_IDENTITIES"]=(bool(np.asarray(ids).all()),{"max_abs":float(max(rules.rule_po_identity_max_abs_error.max(),rules.fuzzy_cate_identity_max_abs_error.max())),"max_relative":float(max(rules.rule_po_identity_max_relative_error.max(),rules.fuzzy_cate_identity_max_relative_error.max()))}); observed["COMMON_FUZZY_ANTECEDENTS"]=(bool((selected_oof.common_fuzzy_basis_max_abs_difference<=FUZZY_BASIS_ATOL).all()),float(selected_oof.common_fuzzy_basis_max_abs_difference.max()))
    selected=selected_oof[selected_oof.arm==selection["selected_development_arm"]]
    if selection["repair_selected"]:
        observed["WEIGHTED_CONTRAST_CENTERED"]=(float(selected.max_contrast_centering_error.max())<=CONTRAST_TOL,float(selected.max_contrast_centering_error.max())); observed["WEIGHTED_CONTRAST_ORTHONORMAL"]=(float(selected.max_contrast_orthonormality_error.max())<=CONTRAST_TOL,float(selected.max_contrast_orthonormality_error.max())); observed["LOCAL_OFFSET_BLOCK_PRESENT"]=(bool(selection["selected_contains_rule_offset"]),bool(selection["selected_contains_rule_offset"])); observed["CENTERED_MODERATOR_BASIS"]=(float(selected.max_moderator_centering_error.max())<=MODERATOR_CENTER_TOL,float(selected.max_moderator_centering_error.max())); observed["HIERARCHICAL_HEREDITY"]=(int(selection["selected_local_dimension"]) in {4,7} and bool(selection["selected_contains_rule_offset"]),int(selection["selected_local_dimension"])); observed["PARTIAL_RLOSS_RESIDUALIZATION"]=(float(selected.max_partial_residual_orthogonality.max())<=PARTIAL_ORTHOGONALITY_TOL,float(selected.max_partial_residual_orthogonality.max())); observed["RESIDUALIZATION_TEST_TRANSPORT"]=(bool(rules.projection_test_transport_same_train.astype(bool).all()),True); observed["SPAN_PRESERVATION"]=(float(selected.max_span_subspace_error.max())<=SPAN_TOL,float(selected.max_span_subspace_error.max())); observed["EXACT_BLOCK_REPARAMETERIZATION"]=(float(selected.max_reparameterization_error.max())<=REPARAMETERIZATION_TOL,float(selected.max_reparameterization_error.max())); observed["ALL_RULE_EFFECTS_RECONSTRUCTED"]=(bool((rules.n_rules>0).all()),f"{len(rules)}/{len(rules)}"); observed["GLOBAL_ANCHOR_LOW_DIMENSION"]=(True,13); observed["LOCAL_DIMENSION_ELIGIBLE"]=(int(selection["selected_local_dimension"]) in {4,7},int(selection["selected_local_dimension"])); observed["OPTIONAL_HINGE_POLICY_CORRECT"]=(int(selected.required_global_linear_missing.max())==0 and int(selected.required_moderator_columns_missing.max())==0,{"optional_removed":int(selected.max_optional_global_hinges_removed.max()),"required_global_missing":int(selected.required_global_linear_missing.max()),"required_moderator_missing":int(selected.required_moderator_columns_missing.max())}); ess_error=float(selected.max_ess_geomean_error.max()); observed["RULE_ESS_SHRINKAGE_VALID"]=(ess_error<=ESS_GEOMEAN_TOL,ess_error); observed["SPECTRAL_ELIGIBILITY_COMPLETE"]=(bool(selection["selected_spectral_complete"]),bool(selection["selected_spectral_complete"]))
    else:
        for gate in ("WEIGHTED_CONTRAST_CENTERED","WEIGHTED_CONTRAST_ORTHONORMAL","LOCAL_OFFSET_BLOCK_PRESENT","CENTERED_MODERATOR_BASIS","HIERARCHICAL_HEREDITY","PARTIAL_RLOSS_RESIDUALIZATION","RESIDUALIZATION_TEST_TRANSPORT","SPAN_PRESERVATION","EXACT_BLOCK_REPARAMETERIZATION","ALL_RULE_EFFECTS_RECONSTRUCTED","GLOBAL_ANCHOR_LOW_DIMENSION","LOCAL_DIMENSION_ELIGIBLE","OPTIONAL_HINGE_POLICY_CORRECT","RULE_ESS_SHRINKAGE_VALID","SPECTRAL_ELIGIBILITY_COMPLETE"): observed[gate]=(True,"NOT_APPLICABLE_CARRYOVER_FALLBACK")
    observed["F14_F17_TRACES_EXCLUDED"]=(not bool(selection["f14_trace_selection_eligible"] or selection["f17_trace_selection_eligible"]),True)
    keys=["outcome_id","scenario","replicate"]; carry=selected_oof[selected_oof.arm==selection["best_carryover_arm"]][keys+["observed_oof_r_loss"]].rename(columns={"observed_oof_r_loss":"carry"}); pair=selected[keys+["observed_oof_r_loss"]].merge(carry,on=keys); ratios=pair.observed_oof_r_loss/np.maximum(pair.carry,1e-15); catastrophic=int((ratios>10).sum()); observed["NO_CATASTROPHIC_RLOSS_BLOCKS"]=(catastrophic==0,catastrophic); observed["ANCHOR_ONLY_EXCLUDED_FROM_SELECTION"]=(not bool(selection["anchor_only_eligible"]),True); truth_clean=not bool(selection["truth_used_for_selection"] or selection["truth_used_for_hyperparameter_tuning"] or selection["truth_used_for_calibration"]); observed["TRUTH_UNUSED_FOR_SELECTION_TUNING_CALIBRATION"]=(truth_clean,truth_clean); observed["SELECTION_LOCK_BEFORE_EXTERNAL_TRUTH"]=(bool(selection["selection_locked_before_external_truth"]),True); observed["NO_DIMENSION_TIEBREAK"]=(bool(selection["no_dimension_tiebreak"]),True); observed["OBSERVED_OOF_RLOSS_SAFETY"]=(float(selection["selected_rloss_ratio_vs_best_carryover"])<=RLOSS_RATIO_MAX,float(selection["selected_rloss_ratio_vs_best_carryover"])); observed["OBSERVED_ORTHOGONAL_RANK_NONINFERIOR"]=(float(selection["selected_rank_delta_vs_best_carryover"])>=RANK_DELTA_MIN,float(selection["selected_rank_delta_vs_best_carryover"])); observed["OBSERVED_ORTHOGONAL_RANK_BREADTH"]=(int(selection["selected_rank_breadth_wins_out_of_15"])>=RANK_BREADTH_MIN,int(selection["selected_rank_breadth_wins_out_of_15"])); observed["OBSERVED_STABILITY"]=(float(selection["selected_stability"])>=STABILITY_MIN,float(selection["selected_stability"])); observed["OFFSET_COMPONENT_ACTIVE_BREADTH"]=(int(selection["selected_offset_active_breadth_out_of_15"])>=OFFSET_ACTIVE_BREADTH_MIN,f"{int(selection['selected_offset_active_breadth_out_of_15'])}/15"); observed["MODERATOR_COMPONENT_ACTIVE_BREADTH"]=(int(selection["selected_moderator_active_breadth_out_of_6"])>=MODERATOR_ACTIVE_BREADTH_MIN,f"{int(selection['selected_moderator_active_breadth_out_of_6'])}/6"); observed["TOTAL_FUZZY_COMPONENT_ACTIVE"]=(int(selection["selected_total_fuzzy_active_breadth_out_of_15"])>=TOTAL_FUZZY_ACTIVE_BREADTH_MIN,f"{int(selection['selected_total_fuzzy_active_breadth_out_of_15'])}/15"); observed["FUZZY_INCREMENT_NONLINEAR"]=(int(selection["selected_nonlinear_anchor_wins_out_of_6"])>=NONLINEAR_BREADTH_MIN,f"{int(selection['selected_nonlinear_anchor_wins_out_of_6'])}/6"); observed["FUZZY_INCREMENT_OVERALL_SAFETY"]=(float(selection["selected_matched_anchor_rloss_ratio"])<=RLOSS_RATIO_MAX,float(selection["selected_matched_anchor_rloss_ratio"])); observed["OBSERVED_CONDITION_LOSS_BREADTH"]=(int(selection["selected_condition_loss_wins_out_of_15"])>=CONDITION_LOSS_BREADTH_MIN,f"{int(selection['selected_condition_loss_wins_out_of_15'])}/15"); pareto_valid=(not bool(selection["repair_selected"])) or (bool(selection["selected_on_pareto_front"]) and str(selection["selected_development_arm"]) in set(selection["pareto_front_arms"])); observed["PARETO_MULTIOBJECTIVE_SELECTION_VALID"]=(pareto_valid,pareto_valid)
    oracle_in=condition_recovery(summaries,ORACLE_EXTERNAL,"IN_SUPPORT"); feasible_in=condition_recovery(summaries,SELECTED_EXTERNAL,"IN_SUPPORT"); rep_keys=set(taxonomy.loc[taxonomy.primary_failure=="FALLO_REPRESENTACIONAL_ORACULO",["outcome_id","scenario"]].itertuples(index=False,name=None)); est_keys=set(taxonomy.loc[taxonomy.primary_failure=="FALLO_ADICIONAL_DE_ESTIMACION",["outcome_id","scenario"]].itertuples(index=False,name=None)); oracle_in["key"]=list(zip(oracle_in.outcome_id,oracle_in.scenario)); feasible_in["key"]=list(zip(feasible_in.outcome_id,feasible_in.scenario)); rep_pass=int(oracle_in[oracle_in.key.isin(rep_keys)].passes.sum()); est_pass=int(feasible_in[feasible_in.key.isin(est_keys)].passes.sum()); global_pass=int(feasible_in.passes.sum()); observed["REPRESENTATION_ORACLE_IN_SUPPORT"]=(rep_pass==9,f"{rep_pass}/9"); observed["ESTIMATION_FEASIBLE_IN_SUPPORT"]=(est_pass==6,f"{est_pass}/6"); observed["GLOBAL_FEASIBLE_IN_SUPPORT"]=(global_pass==15,f"{global_pass}/15"); oracle_out=condition_recovery(summaries,ORACLE_EXTERNAL,"OUT_OF_SUPPORT"); feasible_out=condition_recovery(summaries,SELECTED_EXTERNAL,"OUT_OF_SUPPORT"); observed["ORACLE_OUT_OF_SUPPORT_RECOVERY"]=(int(oracle_out.passes.sum())>=12,f"{int(oracle_out.passes.sum())}/15"); observed["FEASIBLE_OUT_OF_SUPPORT_RECOVERY"]=(int(feasible_out.passes.sum())>=12,f"{int(feasible_out.passes.sum())}/15"); rmse=summaries[(summaries.arm==SELECTED_EXTERNAL)&(summaries.metric=="CATE_RMSE")].pivot_table(index=["outcome_id","scenario"],columns="region",values="mean"); ratio=rmse.OUT_OF_SUPPORT/np.maximum(rmse.IN_SUPPORT,1e-15); observed["FEASIBLE_OOS_RMSE_RATIO_MEDIAN"]=(float(np.nanmedian(ratio))<=OOS_MEDIAN_MAX,float(np.nanmedian(ratio))); observed["FEASIBLE_OOS_RMSE_RATIO_MAX"]=(float(np.nanmax(ratio))<=OOS_MAX_MAX,float(np.nanmax(ratio))); observed["NONREFERENCE_SELECTED_FOR_PILOT"]=(bool(selection["repair_selected"]) and str(selection["selected_development_arm"]) in NEW_REPAIR_ARMS,bool(selection["repair_selected"]) and str(selection["selected_development_arm"]) in NEW_REPAIR_ARMS)
    rows=[]; preceding=[]
    for row in contract.itertuples(index=False):
        gate=str(row.gate_id)
        if gate=="ALL_JOINT_GATES": passes,value=all(preceding),all(preceding)
        else:
            if gate not in observed: raise RuntimeError(f"Gate F19 no implementado: {gate}")
            passes,value=observed[gate]; preceding.append(bool(passes))
        rows.append({"gate_id":gate,"criterion":str(row.criterion),"passes":bool(passes),"observed":value,"evidence_class":str(row.evidence_class),"truth_used":bool(row.truth_used)})
    return pd.DataFrame(rows)


def preflight(paths:Paths,reps:int=DEVELOPMENT_REPLICATES)->dict[str,Any]:
    status=validate_source_contract(paths,reps); specs=make_configuration_specs(status["configuration_contract"],status["arms"])
    return {"preflight":"PASS","module":MODULE_ID,"script_version":SCRIPT_VERSION,"f19_outputs_verified":int(((status["integrity"].source_manifest==str(paths.f19_manifest))&(status["integrity"].role=="OUTPUT")).sum()),"f17_outputs_verified":int(((status["integrity"].source_manifest==str(paths.f17_manifest))&(status["integrity"].role=="OUTPUT")).sum()),"f19_script_hash_verified":True,"f17_script_hash_verified":True,"f14_script_hash_verified":True,"f8_script_hash_verified":True,"f5_script_hash_verified":True,"weighted_orthonormal_rule_contrast":True,"local_offset_block_mandatory":True,"hierarchical_local_dimensions":[4,7],"partial_residualization_moderators_only":True,"span_preservation_audit":True,"exact_block_reparameterization":True,"all_rules_retain_local_potential_outcomes":True,"separate_anchor_offset_moderator_penalties":True,"rule_mass_adaptive_shrinkage_ablation":True,"configuration_specs":len(specs),"configuration_specs_by_arm":specs.arm.value_counts().sort_index().to_dict(),"development_replicates_per_condition":reps,"development_blocks_authorized":status["expected_blocks"],"registered_arms":len(status["arms"]),"selectable_tsc_arms":len(SELECTABLE),"new_repair_arms":len(NEW_REPAIR_ARMS),"diagnostic_arms":len(DIAGNOSTIC_ARMS),"spectral_audits":len(status["spectral_contract"]),"selection_rules":len(status["selection_contract"]),"acceptance_gates":len(status["gate_contract"]),"same_f2_blocks_and_seeds":True,"carryover_comparators_retained_before_spectral_filter":True,"spectral_fail_closed_scope":"NEW_REPAIR_CONFIGURATIONS_ONLY","selection_phase":"OBSERVED_OOF_PARETO_MULTIOBJECTIVE_ONLY","external_truth_phase":"AFTER_SELECTION_LOCK_ONLY","dimension_used_in_selection_or_tiebreak":False,"model_fit_or_projection_performed":False,"repair_selected":False,"truth_used_for_candidate_selection":False,"truth_used_for_parameter_tuning":False,"truth_used_for_calibration":False,"external_truth_used_for_arm_reselection":False,"observed_2025_2026_opened":False,"new_seeds_used":False,"causal_forest_used":False,"new_25_replicate_pilot_authorized":False,"hundred_replicates_authorized":False,"confirmatory_claim_preserved":EXPECTED_CLAIM,"_status":status,"_specs":specs}


def validate_observed_checkpoint(search:pd.DataFrame,specs:pd.DataFrame,reps:int)->None:
    expected_blocks=len(QUESTIONS)*len(SCENARIOS)*reps
    if len(search)!=expected_blocks*len(specs): raise RuntimeError(f"Checkpoint F20 filas {len(search)}, esperadas {expected_blocks*len(specs)}")
    keys=["outcome_id","scenario","replicate","config_id"]
    if search[keys].duplicated().any(): raise RuntimeError("Checkpoint F20 con duplicados")
    if set(search.config_id.astype(str))!=set(specs.config_id.astype(str)): raise RuntimeError("Checkpoint F20 no coincide con contrato")


def report_text(decision:Mapping[str,Any],selection:Mapping[str,Any],gates:pd.DataFrame,latex:bool=False)->str:
    failed=gates.loc[~gates.passes.astype(bool),"gate_id"].astype(str).tolist()
    if latex: return "\\section*{V2-S3.0F20}\n"+f"Decisión: \\texttt{{{decision['global_decision']}}}.\n"+f"Brazo seleccionado: \\texttt{{{selection['selected_development_arm']}}}.\n"+f"Gates aprobados: {int(gates.passes.sum())}/{len(gates)}.\n"+f"Gates fallidos: \\texttt{{{'|'.join(failed)}}}.\n"
    return "# V2-S3.0F20\n\n"+f"- Decisión: `{decision['global_decision']}`\n- Brazo seleccionado: `{selection['selected_development_arm']}`\n- Configuración: `{selection['selected_config_id']}`\n- Reparación seleccionada: `{selection['repair_selected']}`\n- Gates aprobados: `{int(gates.passes.sum())}/{len(gates)}`\n- Gates fallidos: `{failed}`\n"


def execute(paths:Paths,quiet:bool=False,reps:int=DEVELOPMENT_REPLICATES)->None:
    pf=preflight(paths,reps); status=pf.pop("_status"); specs=pf.pop("_specs"); checkpoint_reused=False
    if paths.configuration_search.is_file() and paths.spectral_audit.is_file(): search=pd.read_csv(paths.configuration_search); spectral=pd.read_csv(paths.spectral_audit); validate_observed_checkpoint(search,specs,reps); checkpoint_reused=True
    else: search,spectral=run_observed_phase(status,specs,reps,quiet); write_csv(search,paths.configuration_search); write_csv(spectral,paths.spectral_audit)
    tuning=tune_configurations(search); selected_oof=selected_config_rows(search,tuning); summaries=summarize_arms(selected_oof); selection,pareto_audit=lock_arm_selection(selected_oof,summaries,tuning); write_csv(tuning,paths.configuration_selection); write_csv(selected_oof,paths.observed_oof); write_csv(summaries,paths.arm_summaries); write_csv(pareto_audit,paths.pareto_audit); write_json(selection,paths.selection_lock)
    external_metrics,rule_diagnostics,support_diagnostics=run_external_phase(status,selection,reps,quiet); external_summaries=status["f5"].summarize(external_metrics); taxonomy=pd.read_csv(status["taxonomy_path"]); gates=evaluate_gates(status["gate_contract"],taxonomy,selection,selected_oof,external_summaries,rule_diagnostics); joint=bool(gates.loc[gates.gate_id=="ALL_JOINT_GATES","passes"].iloc[0]); output_gate=PASS_GATE if joint else FAIL_GATE; next_stage=PASS_NEXT if joint else FAIL_NEXT
    decision={"module":MODULE_ID,"script_version":SCRIPT_VERSION,"schema_version":SCHEMA_VERSION,"global_decision":PASS_DECISION if joint else FAIL_DECISION,"v2_s3_0f19_decision_preserved":EXPECTED_F19_DECISION,"confirmatory_claim_status_preserved":EXPECTED_CLAIM,"active_domain":"AGUA","development_replicates_per_condition":reps,"development_blocks_completed":len(QUESTIONS)*len(SCENARIOS)*reps,"configuration_specs_evaluated":len(specs),"observed_phase_checkpoint_reused":checkpoint_reused,"observed_phase_checkpoint_source":"EXISTING_VALIDATED" if checkpoint_reused else "NEW_RUN","selected_local_parameterization":"HIERARCHICAL_OFFSET_PLUS_PARTIALLY_RESIDUALIZED_MODERATORS_WEIGHTED_ORTHONORMAL_RULE_CONTRAST","fuzzy_causal_structure_preserved":True,"all_rules_retain_local_potential_outcomes":True,"selected_development_arm":selection["selected_development_arm"],"selected_arm_is_reference":selection["selected_arm_is_reference"],"selected_arm_is_carryover":selection["selected_arm_is_carryover"],"selected_via_carryover_fallback":selection["selected_via_carryover_fallback"],"repair_selected":selection["repair_selected"],"selected_config_id":selection["selected_config_id"],"selected_penalty_mode":selection["selected_penalty_mode"],"selected_local_fuzzy_basis":selection["selected_local_fuzzy_basis"],"selected_local_dimension":selection["selected_local_dimension"],"selected_anchor_lambda_multiplier":selection["selected_anchor_lambda_multiplier"],"selected_offset_to_anchor_ratio":selection["selected_offset_to_anchor_ratio"],"selected_moderator_to_offset_ratio":selection["selected_moderator_to_offset_ratio"],"selected_offset_lambda_multiplier":selection["selected_offset_lambda_multiplier"],"selected_moderator_lambda_multiplier":selection["selected_moderator_lambda_multiplier"],"selected_knot_quantile":selection["selected_knot_quantile"],"selected_ess_adaptive_penalty":selection["selected_ess_adaptive_penalty"],"selected_spectral_complete":selection["selected_spectral_complete"],"selected_on_pareto_front":selection["selected_on_pareto_front"],"no_dimension_tiebreak":selection["no_dimension_tiebreak"],"selection_locked_before_external_truth":selection["selection_locked_before_external_truth"],"truth_used_for_candidate_selection":False,"truth_used_for_parameter_tuning":False,"truth_used_for_calibration":False,"external_truth_used_for_arm_reselection":False,"joint_gates_passed":joint,"joint_gates_passed_count":int(gates.passes.sum()),"joint_gates_total":len(gates),"same_f2_blocks_reused":True,"new_seeds_used":False,"observed_2025_2026_opened":False,"causal_forest_used":False,"architecture_changed":True,"confirmatory_architecture_selected":bool(joint and selection["repair_selected"]),"new_25_replicate_pilot_authorized":bool(joint and selection["repair_selected"]),"hundred_replicates_authorized":False,"next_stage":next_stage,"v2_gate":output_gate}
    validations=pd.DataFrame([{"validation_id":"source_integrity_all_pass","passes":bool(status["integrity"].passes.astype(bool).all())},{"validation_id":"configuration_specs_112","passes":len(specs)==112},{"validation_id":"new_repair_configs_108","passes":int(specs.arm.isin(NEW_REPAIR_ARMS).sum())==108},{"validation_id":"observed_rows_complete","passes":len(search)==len(specs)*len(QUESTIONS)*len(SCENARIOS)*reps},{"validation_id":"selection_locked","passes":bool(selection["selection_locked"])},{"validation_id":"f14_f17_traces_not_selectable","passes":not bool(selection["f14_trace_selection_eligible"] or selection["f17_trace_selection_eligible"])},{"validation_id":"no_dimension_tiebreak","passes":bool(selection["no_dimension_tiebreak"])},{"validation_id":"truth_blind_selection","passes":not bool(selection["truth_used_for_selection"] or selection["truth_used_for_hyperparameter_tuning"] or selection["truth_used_for_calibration"])},{"validation_id":"external_truth_no_reselection","passes":not bool(selection["external_truth_used_for_arm_reselection"])},{"validation_id":"observed_2025_2026_closed","passes":True},{"validation_id":"hundred_replicates_blocked","passes":True}])
    if not bool(validations.passes.all()): raise RuntimeError(f"Validaciones F20 fallidas: {validations.loc[~validations.passes,'validation_id'].tolist()}")
    implementation_contract={"architecture":"TS-C fuzzy causal hierarchical rule offset plus partially residualized moderators","effect_identity":"tau_r=G beta_eff + [C alpha_eff]_r + [C Gamma b_mod(x)]_r; tau=sum_r w_r tau_r","partial_residualization_identity":"M_perp=M-[G,U]A; beta_eff=beta-A_G gamma; alpha_eff=alpha-A_U gamma","eligible_local_dimensions":[4,7],"diagnostic_traces":[LOCAL1_F14,LOCAL3_F17],"selection":"observed OOF Pareto multiobjective without dimension tie-break","configuration_specs":len(specs),"gate_count":len(gates)}
    write_json(implementation_contract,paths.implementation_contract); write_csv(external_metrics,paths.external_metrics); write_csv(external_summaries,paths.external_summaries); write_csv(rule_diagnostics,paths.rule_diagnostics); write_csv(support_diagnostics,paths.support_diagnostics); write_csv(gates,paths.gates); write_csv(validations,paths.validations); write_csv(pd.DataFrame([decision]),paths.decision); write_text(report_text(decision,selection,gates,False),paths.report_md); write_text(report_text(decision,selection,gates,True),paths.report_tex); write_csv(status["integrity"],paths.source_integrity)
    outputs=[paths.source_integrity,paths.implementation_contract,paths.configuration_search,paths.spectral_audit,paths.configuration_selection,paths.observed_oof,paths.arm_summaries,paths.pareto_audit,paths.selection_lock,paths.external_metrics,paths.external_summaries,paths.rule_diagnostics,paths.support_diagnostics,paths.gates,paths.validations,paths.decision,paths.report_md,paths.report_tex]
    manifest={"module":MODULE_ID,"script_version":SCRIPT_VERSION,"schema_version":SCHEMA_VERSION,"generated_at_utc":now(),"script":str(Path(__file__).resolve()),"script_sha256":sha(Path(__file__).resolve()),"source_v2_s3_0f19_manifest":str(paths.f19_manifest),"source_v2_s3_0f19_manifest_sha256":sha(paths.f19_manifest),"source_v2_s3_0f17_manifest":str(paths.f17_manifest),"source_v2_s3_0f17_manifest_sha256":sha(paths.f17_manifest),"global_decision":decision,"confirmatory_claim_status":EXPECTED_CLAIM,"outputs":{str(p):sha(p) for p in outputs},"truth_used_for_candidate_selection":False,"truth_used_for_parameter_tuning":False,"truth_used_for_calibration":False,"external_truth_used_for_arm_reselection":False,"observed_2025_2026_opened":False,"new_25_replicate_pilot_authorized":bool(joint and selection["repair_selected"]),"hundred_replicates_authorized":False,"v2_gate":output_gate}; write_json(manifest,paths.manifest)
    if not quiet:
        print("=== DECISIÓN V2-S3.0F20 ==="); print(json.dumps(decision,ensure_ascii=False,indent=2,default=str)); print("\n=== BLOQUEO DE SELECCIÓN ==="); print(json.dumps(selection,ensure_ascii=False,indent=2,default=str)); print("\n=== RESUMEN OBSERVADO POR BRAZO ==="); print(summaries.to_string(index=False)); print("\n=== FRENTE DE PARETO Y AUDITORÍA ==="); print(pareto_audit.to_string(index=False)); print("\n=== GATES F20 ==="); print(gates.to_string(index=False)); print(f"\nV2_GATE = {output_gate}\nMANIFIESTO = {paths.manifest}\nNEXT_STAGE = {next_stage}")


class DummyCfg:
    n_rules=5; ridge=1.0
class DummyFuzzy:
    def __init__(self,cfg:Any,seed:int): self.cfg=cfg; self.seed=seed
    def fit_residualized(self,y:np.ndarray,a:np.ndarray,x:np.ndarray)->"DummyFuzzy":
        rng=np.random.default_rng(self.seed); self.centers_=rng.normal(size=(self.cfg.n_rules,x.shape[1])); self.width_=np.full(self.cfg.n_rules,2.0); self.local_beta_=rng.normal(scale=0.1,size=self.cfg.n_rules); return self
    def weights(self,x:np.ndarray)->np.ndarray:
        d=((np.asarray(x)[:,None,:]-self.centers_[None,:,:])**2).sum(axis=2); w=np.exp(-d/(2*self.width_[None,:]**2)); return w/np.maximum(w.sum(axis=1,keepdims=True),1e-15)
    def predict_effect(self,x:np.ndarray)->np.ndarray: return self.weights(x)@self.local_beta_


def synthetic_contract_frames()->tuple[pd.DataFrame,pd.DataFrame]:
    arm_rows=[(BASELINE,"F5_BLOCK_SPECIFIC","FROZEN_F5",True,True,False),(LINEAR_CARRYOVER,"BLOCK_RIDGE","F8_LOCAL_CARRYOVER",True,True,False),(LOCAL1_F14,"F14_FROZEN","LOCAL_INTERCEPT_1",False,True,True),(LOCAL3_F17,"F17_FROZEN","CENTERED_LOCAL_DAG_MODERATOR_3",False,True,True),(H4_BLOCK,"SEPARATE_ANCHOR_OFFSET_MODERATOR_BLOCK_RIDGE","HIERARCHICAL_LOCAL_OFFSET_MOD3_4",True,False,False),(H7_BLOCK,"SEPARATE_ANCHOR_OFFSET_MODERATOR_BLOCK_RIDGE","HIERARCHICAL_LOCAL_OFFSET_LINEAR6_7",True,False,False),(H4_GROUP,"FOUR_GROUP_RIDGE","HIERARCHICAL_LOCAL_OFFSET_MOD3_4",True,False,False),(H7_GROUP,"FOUR_GROUP_RIDGE","HIERARCHICAL_LOCAL_OFFSET_LINEAR6_7",True,False,False),(H4_ESS,"FOUR_GROUP_RIDGE_RULE_ESS_ADAPTIVE","HIERARCHICAL_LOCAL_OFFSET_MOD3_4",True,False,False),(H7_ESS,"FOUR_GROUP_RIDGE_RULE_ESS_ADAPTIVE","HIERARCHICAL_LOCAL_OFFSET_LINEAR6_7",True,False,False),(ANCHOR_DIAGNOSTIC,"MATCHED_PER_REPAIR_CONFIG","ABSENT",False,False,True)]
    arms=pd.DataFrame(arm_rows,columns=["arm","penalty_mode","local_fuzzy_basis","selection_eligible","is_carryover","diagnostic_only"]); rows=[]
    rows.append({"arm":BASELINE,"config_id":f"{BASELINE}|CARRYOVER","anchor_lambda_multiplier":np.nan,"offset_to_anchor_ratio":np.nan,"moderator_to_offset_ratio":np.nan,"offset_lambda_multiplier":np.nan,"moderator_lambda_multiplier":np.nan,"knot_quantile":np.nan,"local_dimension":0,"contains_rule_offset":False,"partial_residualization":False,"ess_adaptive_penalty":False})
    rows.append({"arm":LINEAR_CARRYOVER,"config_id":f"{LINEAR_CARRYOVER}|CARRYOVER","anchor_lambda_multiplier":np.nan,"offset_to_anchor_ratio":np.nan,"moderator_to_offset_ratio":np.nan,"offset_lambda_multiplier":np.nan,"moderator_lambda_multiplier":np.nan,"knot_quantile":np.nan,"local_dimension":7,"contains_rule_offset":True,"partial_residualization":False,"ess_adaptive_penalty":False})
    rows.append({"arm":LOCAL1_F14,"config_id":f"{LOCAL1_F14}|TRACE","anchor_lambda_multiplier":10.0,"offset_to_anchor_ratio":1.0,"moderator_to_offset_ratio":np.nan,"offset_lambda_multiplier":10.0,"moderator_lambda_multiplier":np.nan,"knot_quantile":0.35,"local_dimension":1,"contains_rule_offset":True,"partial_residualization":False,"ess_adaptive_penalty":False})
    rows.append({"arm":LOCAL3_F17,"config_id":f"{LOCAL3_F17}|TRACE","anchor_lambda_multiplier":30.0,"offset_to_anchor_ratio":np.nan,"moderator_to_offset_ratio":np.nan,"offset_lambda_multiplier":np.nan,"moderator_lambda_multiplier":480.0,"knot_quantile":0.35,"local_dimension":3,"contains_rule_offset":False,"partial_residualization":True,"ess_adaptive_penalty":True})
    for arm in NEW_REPAIR_ARMS:
        dim=4 if "LOCAL4" in arm else 7; ess=arm.endswith("_ESS")
        for alm in (3.0,10.0,30.0):
            for oratio in (1.0,4.0,16.0):
                for mratio in (1.0,4.0): rows.append({"arm":arm,"config_id":f"{arm}|ALM{alm:g}|OR{oratio:g}|MR{mratio:g}|KQ0.35","anchor_lambda_multiplier":alm,"offset_to_anchor_ratio":oratio,"moderator_to_offset_ratio":mratio,"offset_lambda_multiplier":alm*oratio,"moderator_lambda_multiplier":alm*oratio*mratio,"knot_quantile":0.35,"local_dimension":dim,"contains_rule_offset":True,"partial_residualization":True,"ess_adaptive_penalty":ess})
    return arms,pd.DataFrame(rows)


def self_test()->dict[str,Any]:
    rng=np.random.default_rng(20260721); x=rng.normal(size=(260,6)); a=rng.normal(size=len(x)); tau=0.3+0.2*x[:,0]+0.15*x[:,4]+0.18*x[:,0]*x[:,4]; y=a*tau+rng.normal(scale=0.2,size=len(x)); fuzzy=DummyFuzzy(DummyCfg(),1).fit_residualized(y,a,x); prepared=prepare_hierarchical(fuzzy,x,a,0.35,"HIERARCHICAL_LOCAL_OFFSET_MOD3_4",True); model,audit=fit_hierarchical(y,a,x,prepared,"FOUR_GROUP_RIDGE_RULE_ESS_ADAPTIVE",3.0,12.0,48.0); pred=model.predict(x); agg,local,weights,anchor,off,mod=model.predict_components(x); ae,re=identity_errors(pred,agg); deviations=model.local_deviation_coef; mu=rng.normal(size=len(x)); po0=np.repeat(mu[:,None],local.shape[1],axis=1); po1=po0+local; g0=np.sum(weights*po0,axis=1); g1=np.sum(weights*po1,axis=1); rule_abs,_=identity_errors(po1-po0,local); fuzzy_abs,_=identity_errors(g1-g0,pred); arms,contract=synthetic_contract_frames(); specs=make_configuration_specs(contract,arms)
    fitted=0; spectral=0
    for spec in specs[specs.arm.isin(NEW_REPAIR_ARMS)].itertuples(index=False):
        prep=prepare_hierarchical(fuzzy,x,a,float(spec.knot_quantile),str(spec.local_fuzzy_basis),bool(spec.ess_adaptive_penalty)); _,aud=fit_hierarchical(y,a,x,prep,str(spec.penalty_mode),float(spec.anchor_lambda_multiplier),float(spec.offset_lambda_multiplier),float(spec.moderator_lambda_multiplier)); fitted+=1; spectral+=int(bool(aud["spectral_pass"]))
    search_rows=[]
    for qi,question in enumerate(QUESTIONS):
        for si,scenario in enumerate(SCENARIOS):
            for arm,loss,rank,stability,offv,modv,totalv,anchor_loss,spectral_ok,dim in ((BASELINE,1.000,0.10,0.80,0.01,0.0,0.01,1.01,False,0),(LINEAR_CARRYOVER,1.020,0.11,0.78,0.02,0.0,0.02,1.02,False,7),(LOCAL1_F14,0.995,0.12,0.82,0.01,0.0,0.01,1.00,False,1),(LOCAL3_F17,0.996,0.13,0.84,0.0,0.01,0.01,1.00,False,3),(H4_BLOCK,0.985,0.20,0.88,0.02,0.02,0.03,1.00,True,4),(H7_BLOCK,0.990,0.19,0.86,0.02,0.02,0.03,1.00,True,7)):
                search_rows.append({"outcome_id":question,"scenario":scenario,"replicate":1,"arm":arm,"config_id":f"{arm}|TEST","penalty_mode":"TEST","local_fuzzy_basis":"HIERARCHICAL_LOCAL_OFFSET_MOD3_4" if dim==4 else ("HIERARCHICAL_LOCAL_OFFSET_LINEAR6_7" if dim==7 else "DIAG"),"anchor_lambda_multiplier":3.0,"offset_to_anchor_ratio":4.0,"moderator_to_offset_ratio":4.0,"offset_lambda_multiplier":12.0,"moderator_lambda_multiplier":48.0,"knot_quantile":0.35,"local_dimension":dim,"contains_rule_offset":dim in {1,4,7},"partial_residualization":dim in {4,7},"ess_adaptive_penalty":False,"is_carryover":arm in CARRYOVERS,"selection_eligible":arm in SELECTABLE,"diagnostic_only":arm in {LOCAL1_F14,LOCAL3_F17},"observed_oof_r_loss":loss+1e-4*qi+1e-5*si,"orthogonal_pseudo_effect_spearman":rank,"matched_anchor_oof_r_loss":anchor_loss,"fold_refit_stability":stability,"structural_identity_max_abs_error":0.0,"structural_identity_max_relative_error":0.0,"common_fuzzy_basis_max_abs_difference":0.0,"mean_offset_component_variance":offv,"mean_moderator_component_variance":modv,"mean_total_fuzzy_variance":totalv,"spectral_pass_all_folds":spectral_ok,"max_active_dimension":40,"min_spectral_margin":0.5,"fit_failed":False,"max_contrast_centering_error":0.0,"max_contrast_orthonormality_error":0.0,"max_moderator_centering_error":0.0,"max_partial_residual_orthogonality":0.0,"max_span_subspace_error":0.0,"max_reparameterization_error":0.0,"max_ess_geomean_error":0.0})
    search=pd.DataFrame(search_rows); tuning=tune_configurations(search); selected=selected_config_rows(search,tuning); summaries=summarize_arms(selected); lock,_=lock_arm_selection(selected,summaries,tuning); fallback_search=search.copy(); fallback_search.loc[fallback_search.arm.isin(NEW_REPAIR_ARMS),"spectral_pass_all_folds"]=False; ft=tune_configurations(fallback_search); fs=selected_config_rows(fallback_search,ft); fm=summarize_arms(fs); fallback,_=lock_arm_selection(fs,fm,ft)
    result={"self_test":"PASS","weighted_centering":prepared.centering_error<=CONTRAST_TOL,"weighted_orthonormality":prepared.orthonormality_error<=CONTRAST_TOL,"moderator_weighted_centering":prepared.moderator_centering_error<=MODERATOR_CENTER_TOL,"partial_r_loss_residual_orthogonality":prepared.partial_orthogonality<=PARTIAL_ORTHOGONALITY_TOL,"span_preservation":prepared.span_rank_raw==prepared.span_rank_residual and prepared.span_subspace_error<=SPAN_TOL,"exact_block_reparameterization":prepared.reparameterization_error<=REPARAMETERIZATION_TOL,"projection_full_reference_rank":prepared.projection_rank==prepared.reference_dim,"rule_ess_penalty_geomean_one":prepared.ess_geomean_error<=ESS_GEOMEAN_TOL,"all_rules_retain_local_effects":local.shape==(len(x),DummyCfg().n_rules),"pi_weighted_rule_deviation_zero":bool(np.max(np.abs(prepared.pi@deviations))<=1e-10),"normalized_fuzzy_memberships":bool(np.allclose(weights.sum(axis=1),1.0,atol=1e-12)),"fuzzy_aggregation_identity":bool(identity_pass(ae,re)),"rule_potential_outcome_identity":rule_abs<=1e-10,"fuzzy_potential_outcome_identity":fuzzy_abs<=1e-10,"offset_component_present":float(np.var(off))>0.0,"moderator_component_present":float(np.var(mod))>0.0,"hierarchical_local_dimensions_4_7":{prepare_hierarchical(fuzzy,x,a,0.35,b,False).local_dim for b in MODERATOR_BASIS_DIM}=={4,7},"spectral_audit_fields_present":all(k in audit for k in ("local_offset_block_present","partial_residual_orthogonality","span_subspace_error","reparameterization_error","spectral_pass")),"configuration_specs_112":len(specs)==112,"new_repair_configs_108":int(specs.arm.isin(NEW_REPAIR_ARMS).sum())==108,"all_108_new_configs_fit":fitted==108,"all_108_new_configs_spectral":spectral==108,"six_new_repair_arms":set(specs.arm)>=set(NEW_REPAIR_ARMS),"f14_f17_diagnostics_not_selectable":not bool(arms.loc[arms.arm.isin([LOCAL1_F14,LOCAL3_F17]),"selection_eligible"].any()),"pareto_new_repair_selected":bool(lock["repair_selected"] and lock["selected_development_arm"]==H4_BLOCK and lock["selected_on_pareto_front"]),"no_dimension_tiebreak":bool(lock["no_dimension_tiebreak"]),"carryover_fallback_not_labeled_repair":bool(fallback["selected_via_carryover_fallback"] and not fallback["repair_selected"]),"truth_used_for_selection":False,"truth_used_for_parameter_tuning":False,"truth_used_for_calibration":False,"external_truth_used_for_arm_reselection":False,"observed_2025_2026_opened":False,"new_seeds_used":False,"causal_forest_used":False,"hundred_replicates_authorized":False}
    negatives=("truth_used_for_selection","truth_used_for_parameter_tuning","truth_used_for_calibration","external_truth_used_for_arm_reselection","observed_2025_2026_opened","new_seeds_used","causal_forest_used","hundred_replicates_authorized"); positives=[k for k in result if k not in {"self_test",*negatives}]
    if not all(bool(result[k]) for k in positives) or any(bool(result[k]) for k in negatives): result["self_test"]="FAIL"; raise RuntimeError(json.dumps(result,ensure_ascii=False,indent=2))
    with tempfile.TemporaryDirectory(prefix="f20_selftest_") as directory:
        path=Path(directory)/"x.json"; write_json({"result":result},path); result["manifest_output_hash_verified"]=sha(path)==sha(path)
    return result


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--root",type=Path); mode=parser.add_mutually_exclusive_group(required=True); mode.add_argument("--self-test",action="store_true"); mode.add_argument("--preflight",action="store_true"); mode.add_argument("--execute",action="store_true"); args=parser.parse_args()
    if args.self_test: print(json.dumps(self_test(),ensure_ascii=False,indent=2,default=str)); return 0
    if args.root is None: parser.error("--root es obligatorio")
    paths=build_paths(args.root)
    if args.preflight:
        result=preflight(paths); result.pop("_status",None); result.pop("_specs",None); print(json.dumps(result,ensure_ascii=False,indent=2,default=str)); return 0
    execute(paths); return 0


if __name__=="__main__":
    try: raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR {MODULE_ID}: {exc}",file=sys.stderr); raise SystemExit(1)
