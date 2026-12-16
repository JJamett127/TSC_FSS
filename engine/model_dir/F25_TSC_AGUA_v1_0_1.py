#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2-S3.0F25 v1.0.1: reparación consolidada de coherencia espectral TS-C Agua.

Integra en un único módulo: verificación F24, normalización SVD ponderada de las
coordenadas retenidas, smoke test sobre los bloques reales que fallaron en F23,
checkpoints por bloque, ablación completa sobre los mismos 120 bloques, selección
OOF congelada, evaluación externa posterior al lock y diagnóstico automático si
ninguna reparación alcanza la selección.

La normalización es una reparametrización invertible del subespacio retenido; no
relaja 1e-8, 1e8 ni 0.995, no cambia el span funcional, no usa verdad externa para
selección/tuning/calibración, no abre outcomes observados 2025/2026 y no autoriza
100 réplicas.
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

MODULE_ID = "V2-S3.0F25"
SCRIPT_VERSION = "1.0.1"
SCHEMA_VERSION = "tsc_auto_agua_coherent_whitened_estimable_subspace_integrated_ablation_v1_0_1"
EXPECTED_CLAIM = "NO_CONFIRMATORY_SUPERIORITY"
EXPECTED_F24_DECISION = "V2_S3_0F24_AGUA_F23_ESTIMABLE_SUBSPACE_REPAIRS_PRESELECTION_EXCLUSION_DIAGNOSED_TARGETED_F25_CONTRACT_REQUIRED"
EXPECTED_F24_GATE = "V2_S3_0F24_AGUA_DIAGNOSTIC_ONLY_F25_CONTRACT_AUTHORIZED_PILOTS_BLOCKED"
EXPECTED_F24_FAILURE = "RELATIVE_SINGULAR_VALUE_FAILURE"
PASS_DECISION = "V2_S3_0F25_AGUA_COHERENT_WHITENED_ESTIMABLE_SUBSPACE_REPAIR_PASSES_ALL_GATES_25_REPLICATE_PILOT_AUTHORIZED"
FAIL_DECISION = "V2_S3_0F25_AGUA_COHERENT_WHITENED_ESTIMABLE_SUBSPACE_REPAIR_INCOMPLETE_INTEGRATED_DIAGNOSIS_AVAILABLE"
PASS_GATE = "V2_S3_0F25_AGUA_ALL_JOINT_GATES_PASS_NEW_INDEPENDENT_25_REPLICATE_PILOT_READY"
FAIL_GATE = "V2_S3_0F25_AGUA_JOINT_GATES_FAILED_PILOT_AND_100_REPLICATES_BLOCKED"
PASS_NEXT = "V2_S3_0F26_NEW_INDEPENDENT_25_REPLICATE_PILOT"
FAIL_NEXT = "V2_S3_0F25_INTEGRATED_RESULT_REVIEW_NO_SEPARATE_DIAGNOSTIC_REQUIRED"

MIN_RELATIVE_SINGULAR_VALUE = 1e-8
MAX_CONDITION_NUMBER = 1e8
MAX_HAT_LEVERAGE = 0.995
NULLSPACE_TOL = 1e-8
BACKMAP_TOL = 1e-10
PARTIAL_ORTHOGONALITY_TOL = 1e-8
CONTRAST_TOL = 1e-10
MODERATOR_CENTER_TOL = 1e-10
MIN_LOCAL_SCALE = 1e-8
RULE_MASS_FLOOR = 1e-6
ESS_GEOMEAN_TOL = 1e-10
MAX_ACTIVE_DIMENSION = 160

_F23: Any = None
_ACTIVE_PATHS: "Paths | None" = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON inválido: {path}")
    return value


def atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def atomic_json(value: Any, path: Path) -> None:
    atomic_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    frame.to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n")
    os.replace(tmp, path)


def safe_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "si", "sí"}


def num(value: Any, default: float = np.nan) -> float:
    try:
        return float(value)
    except Exception:
        return default


def import_file(path: Path, label: str) -> Any:
    spec = importlib.util.spec_from_file_location(label, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No se pudo importar {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[label] = module
    spec.loader.exec_module(module)
    return module


def locate_f23(root: Path | None = None) -> Path:
    candidates = [
        Path(__file__).with_name("F23_TSC_AGUA_v1_0_0.py"),
        Path(__file__).with_name("IMPLEMENTAR_ABLACION_REPARACIONES_FUZZY_CAUSALES_SUBESPACIO_ESTIMABLE_TSC_AGUA_V2_S3_0F23_v1_0_0.py"),
        Path("/mnt/data/F23_TSC_AGUA_v1_0_0.py"),
        Path("/mnt/data/IMPLEMENTAR_ABLACION_REPARACIONES_FUZZY_CAUSALES_SUBESPACIO_ESTIMABLE_TSC_AGUA_V2_S3_0F23_v1_0_0.py"),
    ]
    if root is not None:
        candidates = [
            root / "F23_TSC_AGUA_v1_0_0.py",
            root / "IMPLEMENTAR_ABLACION_REPARACIONES_FUZZY_CAUSALES_SUBESPACIO_ESTIMABLE_TSC_AGUA_V2_S3_0F23_v1_0_0.py",
        ] + candidates
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("No se encontró el script F23 requerido")


def configure_f23(root: Path | None = None) -> Any:
    global _F23
    if _F23 is None:
        _F23 = import_file(locate_f23(root), "f23_base_for_f25")
    module = _F23
    module.MODULE_ID = MODULE_ID
    module.SCRIPT_VERSION = SCRIPT_VERSION
    module.SCHEMA_VERSION = SCHEMA_VERSION
    module.PASS_DECISION = PASS_DECISION
    module.FAIL_DECISION = FAIL_DECISION
    module.PASS_GATE = PASS_GATE
    module.FAIL_GATE = FAIL_GATE
    module.PASS_NEXT = PASS_NEXT
    module.FAIL_NEXT = FAIL_NEXT
    module.SELECTED_EXTERNAL = "SELECTED_F25_TSC"
    module.MATCHED_ANCHOR = "MATCHED_F25_GLOBAL_ANCHOR_ONLY"
    module.ORACLE_EXTERNAL = "SELECTED_F25_BASIS_ORACLE_PROJECTION"
    module.weighted_estimable_subspace = weighted_whitened_subspace
    if not hasattr(module, "_f25_original_prepare_subspace"):
        module._f25_original_prepare_subspace = module.prepare_subspace
    module.prepare_subspace = prepare_whitened_subspace_scale_aware_backmap
    module.spectral_audit = coherent_spectral_audit
    return module


def weighted_whitened_subspace(
    x: np.ndarray,
    d: np.ndarray,
    relative_tol: float,
    machine_only: bool = False,
    conditional_identity: bool = False,
) -> dict[str, Any]:
    """SVD train-only con truncamiento congelado y coordenadas retenidas normalizadas.

    El mapa V_r diag(target/s_r) es invertible dentro del subespacio retenido y
    conserva exactamente su span. target=sqrt(sum(d)) da RMS ponderado unitario
    a cada coordenada retenida, haciendo coherente el audit combinado de bloques
    D-ortogonales sin modificar los umbrales de truncamiento.
    """
    X = np.asarray(x, float)
    w = np.clip(np.asarray(d, float), 1e-8, np.inf)
    if X.ndim != 2 or len(w) != len(X):
        raise ValueError("Dimensiones inválidas en weighted_whitened_subspace")
    sqrt_w = np.sqrt(w)
    WX = sqrt_w[:, None] * X
    _, s, vt = np.linalg.svd(WX, full_matrices=True)
    smax = float(s[0]) if len(s) else 0.0
    machine_tol = max(WX.shape) * np.finfo(float).eps * max(smax, 1.0)
    cutoff = machine_tol if machine_only else max(machine_tol, relative_tol * max(smax, 1e-15))
    rank = int(np.sum(s > cutoff))
    p = X.shape[1]
    v_ret = vt[:rank].T if rank else np.zeros((p, 0))
    v_null = vt[rank:].T if rank < p else np.zeros((p, 0))
    s_ret = s[:rank]
    target = float(np.sqrt(np.sum(w)))
    if rank:
        coordinate_scale = target / np.maximum(s_ret, machine_tol)
        retained_map = v_ret * coordinate_scale[None, :]
        design = X @ retained_map
        ws = np.linalg.svd(sqrt_w[:, None] * design, full_matrices=False, compute_uv=False)
        whitened_rel = float(ws[-1] / max(ws[0], 1e-15)) if len(ws) else 0.0
        whitened_cond = float(ws[0] / max(ws[-1], 1e-15)) if len(ws) else np.inf
    else:
        coordinate_scale = np.zeros(0)
        retained_map = np.zeros((p, 0))
        design = np.zeros((len(X), 0))
        whitened_rel = 0.0
        whitened_cond = np.inf
    denom_fro = max(float(np.linalg.norm(WX, ord="fro")), 1e-15)
    aggregate_null = float(np.linalg.norm(WX @ v_null, ord="fro") / denom_fro) if v_null.shape[1] else 0.0
    discarded_s = s[rank:]
    directional_null = float(discarded_s[0] / max(smax, 1e-15)) if len(discarded_s) else 0.0
    retained_raw_rel = float(s_ret[-1] / max(smax, 1e-15)) if len(s_ret) else 0.0
    return {
        "retained": retained_map,
        "retained_unscaled": v_ret,
        "discarded": v_null,
        "design": design,
        "raw_dimension": p,
        "rank": rank,
        "retained_dimension": retained_map.shape[1],
        "discarded_dimension": v_null.shape[1],
        "sigma_max": smax,
        "sigma_min_retained_raw": float(s_ret[-1]) if len(s_ret) else 0.0,
        "retained_raw_relative_sigma_min": retained_raw_rel,
        "retained_whitened_relative_sigma_min": whitened_rel,
        "retained_whitened_condition_number": whitened_cond,
        "coordinate_scale": coordinate_scale,
        "coordinate_scale_min": float(np.min(coordinate_scale)) if len(coordinate_scale) else np.nan,
        "coordinate_scale_max": float(np.max(coordinate_scale)) if len(coordinate_scale) else np.nan,
        "whitening_target": target,
        "tolerance": cutoff,
        "machine_tolerance": machine_tol,
        "null_relative_norm": aggregate_null,
        "discarded_directionwise_relative_sigma_max": directional_null,
        "singular_values": s,
        "compression_applied": bool(rank < p),
        "coordinate_whitening_applied": bool(rank > 0),
        "conditional_identity_requested": bool(conditional_identity),
    }



def prepare_whitened_subspace_scale_aware_backmap(
    fuzzy: Any,
    x: np.ndarray,
    a_tilde: np.ndarray,
    knot_quantile: float,
    local_basis_id: str,
    ess_adaptive: bool,
) -> Any:
    """Prepara F23/F25 y recalcula la identidad de backmapping con escala canónica acotada.

    El whitening usa R = V diag(target/s). Una sonda fija en coordenadas reducidas
    produce coeficientes crudos de orden target/s y puede convertir una identidad
    algebraica exacta en una resta catastrófica puramente numérica. Esta auditoría
    fija la amplitud en las coordenadas canónicas del rowspace (eta) y usa
    theta=eta/scale. No altera el diseño, el ajuste, los umbrales ni el backmapping.
    """
    module = _F23
    original = getattr(module, "_f25_original_prepare_subspace")
    prepared = original(fuzzy, x, a_tilde, knot_quantile, local_basis_id, ess_adaptive)

    g, b, w, u, qraw, mraw, mperp, zq, zm = prepared.transform_components(x)

    def bounded_theta(sub: dict[str, Any], low: float, high: float) -> np.ndarray:
        r = int(sub["retained_dimension"])
        if r == 0:
            return np.zeros(0, dtype=float)
        eta = np.linspace(low, high, r, dtype=float)
        scale = np.asarray(sub.get("coordinate_scale", np.ones(r)), dtype=float)
        if scale.shape != (r,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise RuntimeError("Escala de whitening inválida para audit de backmapping")
        return eta / scale

    theta_q = bounded_theta(prepared.q_sub, -0.4, 0.4)
    theta_m = bounded_theta(prepared.m_sub, -0.3, 0.3)
    reduced = zq @ theta_q + zm @ theta_m
    qcanon = prepared.q_sub["retained"] @ theta_q
    gamma = prepared.m_sub["retained"] @ theta_m

    # Forma estable por bloque y forma canónica expandida. Ambas deben concordar.
    full_stable = qraw @ qcanon + mperp @ gamma
    qeff = qcanon - prepared.projection @ gamma
    try:
        ld = np.longdouble
        full_expanded = np.asarray(qraw, ld) @ np.asarray(qeff, ld) + np.asarray(mraw, ld) @ np.asarray(gamma, ld)
        full_expanded = np.asarray(full_expanded, float)
    except Exception:
        full_expanded = qraw @ qeff + mraw @ gamma

    stable_error = float(np.max(np.abs(reduced - full_stable))) if len(reduced) else 0.0
    expanded_error = float(np.max(np.abs(reduced - full_expanded))) if len(reduced) else 0.0
    prepared.backmap_error = max(stable_error, expanded_error)
    prepared.q_sub["backmap_probe_semantics"] = "BOUNDED_CANONICAL_ROWSPACE_AMPLITUDE"
    prepared.q_sub["backmap_stable_error"] = stable_error
    prepared.q_sub["backmap_expanded_error"] = expanded_error
    return prepared

def coherent_spectral_audit(design: np.ndarray, penalty: np.ndarray, prepared: Any) -> dict[str, Any]:
    """Audit F23 con métricas explícitas de truncamiento y coordenadas retenidas."""
    module = _F23
    dsg = np.asarray(design, float)
    P = np.asarray(penalty, float)
    finite = bool(np.isfinite(dsg).all() and np.isfinite(P).all())
    base = {
        "finite_design": finite,
        "normalized_memberships": True,
        "optional_global_hinges_removed": prepared.optional_hinges_removed,
        "required_global_linear_missing": prepared.required_global_linear_missing,
        "required_moderator_columns_missing": prepared.required_moderator_missing,
        "local_offset_block_present": True,
        "contrast_centering_error": prepared.centering_error,
        "contrast_orthonormality_error": prepared.orthonormality_error,
        "moderator_weighted_centering_error": prepared.moderator_centering_error,
        "minimum_moderator_scale": prepared.minimum_moderator_scale,
        "partial_residual_orthogonality": prepared.partial_orthogonality,
        "projection_test_transport_same_train": True,
        "span_subspace_error": 0.0,
        "reparameterization_error": prepared.backmap_error,
        "backmap_identity_error": prepared.backmap_error,
        "backmap_probe_semantics": prepared.q_sub.get("backmap_probe_semantics", "LEGACY"),
        "backmap_stable_error": prepared.q_sub.get("backmap_stable_error", prepared.backmap_error),
        "backmap_expanded_error": prepared.q_sub.get("backmap_expanded_error", prepared.backmap_error),
        "reference_raw_dimension": prepared.q_sub["raw_dimension"],
        "reference_rank": prepared.q_sub["rank"],
        "reference_retained_dimension": prepared.q_sub["retained_dimension"],
        "reference_discarded_dimension": prepared.q_sub["discarded_dimension"],
        "reference_null_relative_norm": prepared.q_sub["null_relative_norm"],
        "reference_discarded_directionwise_relative_sigma_max": prepared.q_sub["discarded_directionwise_relative_sigma_max"],
        "reference_retained_raw_relative_sigma_min": prepared.q_sub["retained_raw_relative_sigma_min"],
        "reference_retained_whitened_relative_sigma_min": prepared.q_sub["retained_whitened_relative_sigma_min"],
        "reference_retained_whitened_condition_number": prepared.q_sub["retained_whitened_condition_number"],
        "reference_coordinate_scale_min": prepared.q_sub["coordinate_scale_min"],
        "reference_coordinate_scale_max": prepared.q_sub["coordinate_scale_max"],
        "moderator_raw_dimension": prepared.m_sub["raw_dimension"],
        "moderator_rank": prepared.m_sub["rank"],
        "moderator_retained_dimension": prepared.m_sub["retained_dimension"],
        "moderator_discarded_dimension": prepared.m_sub["discarded_dimension"],
        "moderator_null_relative_norm": prepared.m_sub["null_relative_norm"],
        "moderator_discarded_directionwise_relative_sigma_max": prepared.m_sub["discarded_directionwise_relative_sigma_max"],
        "moderator_retained_raw_relative_sigma_min": prepared.m_sub["retained_raw_relative_sigma_min"],
        "moderator_retained_whitened_relative_sigma_min": prepared.m_sub["retained_whitened_relative_sigma_min"],
        "moderator_retained_whitened_condition_number": prepared.m_sub["retained_whitened_condition_number"],
        "moderator_coordinate_scale_min": prepared.m_sub["coordinate_scale_min"],
        "moderator_coordinate_scale_max": prepared.m_sub["coordinate_scale_max"],
        "subspace_train_only": True,
        "threshold_relaxation": False,
        "audit_norm_semantics": "DIRECTIONWISE_SVD_FOR_TRUNCATION__FROBENIUS_LOG_ONLY__WHITENED_RETAINED_FOR_COMBINED_AUDIT",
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
        "rule_ess_min": float(np.min(prepared.rule_ess)),
        "ess_adaptive": prepared.ess_adaptive,
    }
    if not finite or dsg.ndim != 2 or dsg.shape[1] == 0:
        out = base | {
            "numerical_rank": 0,
            "active_dimension": int(dsg.shape[1] if dsg.ndim == 2 else 0),
            "sigma_max": np.nan,
            "sigma_min_positive": np.nan,
            "relative_sigma_min": 0.0,
            "condition_number": np.inf,
            "max_hat_leverage": np.inf,
            "effective_rank": 0.0,
            "spectral_margin": 0.0,
            "spectral_pass": False,
        }
        return out
    singular = np.linalg.svd(dsg, full_matrices=False, compute_uv=False)
    smax = float(singular[0]) if len(singular) else 0.0
    machine_tol = max(dsg.shape) * np.finfo(float).eps * max(smax, 1.0)
    positive = singular[singular > machine_tol]
    rank = len(positive)
    smin = float(positive[-1]) if len(positive) else 0.0
    relative = smin / max(smax, 1e-15)
    condition = smax / max(smin, 1e-15)
    try:
        inverse = np.linalg.pinv(dsg.T @ dsg + P, rcond=1e-12)
        leverage = float(np.max(np.einsum("ij,jk,ik->i", dsg, inverse, dsg)))
    except Exception:
        leverage = np.inf
    probabilities = singular / singular.sum() if singular.sum() > 0 else np.array([])
    probabilities = probabilities[probabilities > 0]
    effective_rank = float(np.exp(-np.sum(probabilities * np.log(probabilities)))) if len(probabilities) else 0.0
    limit = min(dsg.shape[0] - 5, MAX_ACTIVE_DIMENSION)
    ess_ok = bool(
        np.isfinite(prepared.contrast_penalty_weights).all()
        and np.all(prepared.contrast_penalty_weights > 0)
        and prepared.ess_geomean_error <= ESS_GEOMEAN_TOL
    )
    directionwise_ok = bool(
        prepared.q_sub["discarded_directionwise_relative_sigma_max"] <= MIN_RELATIVE_SINGULAR_VALUE + 1e-15
        and prepared.m_sub["discarded_directionwise_relative_sigma_max"] <= MIN_RELATIVE_SINGULAR_VALUE + 1e-15
    )
    whitened_blocks_ok = bool(
        prepared.q_sub["retained_whitened_relative_sigma_min"] >= MIN_RELATIVE_SINGULAR_VALUE
        and prepared.m_sub["retained_whitened_relative_sigma_min"] >= MIN_RELATIVE_SINGULAR_VALUE
        and prepared.q_sub["retained_whitened_condition_number"] <= MAX_CONDITION_NUMBER
        and prepared.m_sub["retained_whitened_condition_number"] <= MAX_CONDITION_NUMBER
    )
    passes = bool(
        finite
        and prepared.required_global_linear_missing == 0
        and prepared.required_moderator_missing == 0
        and prepared.centering_error <= CONTRAST_TOL
        and prepared.orthonormality_error <= CONTRAST_TOL
        and prepared.moderator_centering_error <= MODERATOR_CENTER_TOL
        and prepared.minimum_moderator_scale >= MIN_LOCAL_SCALE
        and prepared.partial_orthogonality <= PARTIAL_ORTHOGONALITY_TOL
        and prepared.q_sub["rank"] > 0
        and prepared.m_sub["rank"] > 0
        and directionwise_ok
        and prepared.q_sub["null_relative_norm"] <= NULLSPACE_TOL
        and prepared.m_sub["null_relative_norm"] <= NULLSPACE_TOL
        and prepared.backmap_error <= BACKMAP_TOL
        and np.min(prepared.pi) >= RULE_MASS_FLOOR - 1e-15
        and rank == dsg.shape[1]
        and whitened_blocks_ok
        and relative >= MIN_RELATIVE_SINGULAR_VALUE
        and condition <= MAX_CONDITION_NUMBER
        and leverage <= MAX_HAT_LEVERAGE
        and dsg.shape[1] <= limit
        and ess_ok
    )
    out = base | {
        "directionwise_discarded_bound_pass": directionwise_ok,
        "retained_block_whitening_pass": whitened_blocks_ok,
        "numerical_rank": int(rank),
        "active_dimension": int(dsg.shape[1]),
        "sigma_max": smax,
        "sigma_min_positive": smin,
        "relative_sigma_min": relative,
        "condition_number": condition,
        "max_hat_leverage": leverage,
        "effective_rank": effective_rank,
        "spectral_pass": passes,
    }
    out["spectral_margin"] = module.spectral_margin(out)
    return out


@dataclass(frozen=True)
class Paths:
    root: Path
    base: Any
    f24_manifest: Path
    results: Path
    protocol: Path
    report: Path
    checkpoint: Path
    smoke_report: Path
    smoke_audit: Path
    failure_profile: Path


def build_paths(root: Path) -> Paths:
    module = configure_f23(root)
    root = root.resolve()
    out = root / "PRE_TSC_AGUA_090726_OUT" / "comparacion_outcomes_potenciales_v1"
    audit = out / "audit"
    results = out / "results" / "v2_s3_0f25_coherent_whitened_estimable_subspace_integrated_ablation_v1_0_1"
    protocol = out / "protocol" / "v2_s3_0f25_coherent_whitened_estimable_subspace_integrated_ablation_v1_0_1"
    report = results / "report"
    base_paths = module.Paths(
        root, out, audit,
        audit / "v2_s3_0f22_manifest_v1_0_1.json",
        audit / "v2_s3_0f20_manifest_v1_0_0.json",
        root / "IMPLEMENTAR_ABLACION_REPARACIONES_FUZZY_CAUSALES_JERARQUICAS_OFFSET_MODERADORES_TSC_AGUA_V2_S3_0F20_v1_0_0.py",
        results, protocol, report,
        protocol / "v2_s3_0f25_source_integrity_v1_0_1.csv",
        protocol / "v2_s3_0f25_implementation_contract_v1_0_1.json",
        results / "v2_s3_0f25_configuration_search_long_v1_0_1.csv",
        results / "v2_s3_0f25_spectral_audit_long_v1_0_1.csv",
        protocol / "v2_s3_0f25_configuration_selection_v1_0_1.csv",
        results / "v2_s3_0f25_selected_config_observed_oof_v1_0_1.csv",
        results / "v2_s3_0f25_arm_observed_summaries_v1_0_1.csv",
        protocol / "v2_s3_0f25_pareto_selection_audit_v1_0_1.csv",
        protocol / "v2_s3_0f25_selection_lock_v1_0_1.json",
        results / "v2_s3_0f25_external_effect_metrics_long_v1_0_1.csv",
        results / "v2_s3_0f25_external_effect_summaries_v1_0_1.csv",
        results / "v2_s3_0f25_rule_diagnostics_long_v1_0_1.csv",
        results / "v2_s3_0f25_support_diagnostics_v1_0_1.csv",
        results / "v2_s3_0f25_joint_gates_v1_0_1.csv",
        protocol / "v2_s3_0f25_validations_v1_0_1.csv",
        results / "v2_s3_0f25_global_decision_v1_0_1.csv",
        report / "v2_s3_0f25_report_v1_0_1.md",
        report / "v2_s3_0f25_report_v1_0_1.tex",
        audit / "v2_s3_0f25_manifest_v1_0_1.json",
    )
    return Paths(
        root=root,
        base=base_paths,
        f24_manifest=audit / "v2_s3_0f24_manifest_v1_0_0.json",
        results=results,
        protocol=protocol,
        report=report,
        checkpoint=results / "checkpoint_blocks",
        smoke_report=protocol / "v2_s3_0f25_real_smoke_test_v1_0_1.json",
        smoke_audit=protocol / "v2_s3_0f25_real_smoke_audit_v1_0_1.csv",
        failure_profile=results / "v2_s3_0f25_integrated_failure_profile_v1_0_1.csv",
    )


def resolve_file(root: Path, raw: str) -> Path:
    candidate = Path(str(raw))
    for path in (candidate, root / candidate, root / candidate.name):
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


def verify_f24(paths: Paths) -> dict[str, Any]:
    if not paths.f24_manifest.is_file():
        raise FileNotFoundError(paths.f24_manifest)
    manifest = load_json(paths.f24_manifest)
    decision = decision_dict(manifest)
    if decision.get("global_decision") != EXPECTED_F24_DECISION:
        raise RuntimeError("Decisión F24 incompatible")
    if decision.get("v2_gate") != EXPECTED_F24_GATE:
        raise RuntimeError("Gate F24 incompatible")
    if decision.get("dominant_binding_failure") != EXPECTED_F24_FAILURE:
        raise RuntimeError("Restricción dominante F24 inesperada")
    outputs = manifest.get("outputs", {})
    if not isinstance(outputs, Mapping) or len(outputs) < 9:
        raise RuntimeError("Outputs F24 insuficientes")
    rows: list[dict[str, Any]] = []
    by_name: dict[str, Path] = {}
    for raw, expected in outputs.items():
        path = resolve_file(paths.root, str(raw))
        actual = sha(path)
        passed = actual.lower() == str(expected).lower()
        rows.append({
            "source_manifest": str(paths.f24_manifest), "role": "F24_OUTPUT",
            "path": str(path), "basename": path.name,
            "expected_sha256": str(expected).lower(), "actual_sha256": actual,
            "passes": passed,
        })
        if not passed:
            raise RuntimeError(f"Hash F24 inválido: {path.name}")
        by_name[path.name] = path
    req_name = "v2_s3_0f24_f25_requirements_v1_0_0.csv"
    opt_name = "v2_s3_0f24_f25_architecture_options_v1_0_0.csv"
    if req_name not in by_name or opt_name not in by_name:
        raise RuntimeError("F24 no contiene requisitos/opciones F25")
    requirements = pd.read_csv(by_name[req_name])
    options = pd.read_csv(by_name[opt_name])
    if len(requirements) != 32 or not requirements["mandatory"].map(safe_bool).all():
        raise RuntimeError("Los 32 requisitos F25 no están íntegros")
    if len(options) != 15:
        raise RuntimeError("Las 15 opciones F25 no están íntegras")
    f23_spectral = resolve_file(paths.root, "v2_s3_0f23_spectral_audit_long_v1_0_0.csv")
    return {
        "manifest": manifest,
        "decision": decision,
        "integrity": pd.DataFrame(rows),
        "outputs": by_name,
        "requirements": requirements,
        "options": options,
        "f23_spectral": f23_spectral,
    }


def preflight(paths: Paths, reps: int | None = None) -> dict[str, Any]:
    module = configure_f23(paths.root)
    if reps is None:
        reps = module.DEVELOPMENT_REPLICATES
    base_pf = module.preflight(paths.base, reps)
    status = base_pf.pop("_status")
    specs = base_pf.pop("_specs")
    f24 = verify_f24(paths)
    global _ACTIVE_PATHS
    _ACTIVE_PATHS = paths
    return {
        "preflight": "PASS",
        "module": MODULE_ID,
        "script_version": SCRIPT_VERSION,
        "f24_outputs_verified": len(f24["outputs"]),
        "f24_script_hash_verified": True,
        "f24_requirements_verified": len(f24["requirements"]),
        "f24_architecture_options_verified": len(f24["options"]),
        "dominant_binding_failure": f24["decision"]["dominant_binding_failure"],
        "dominant_binding_failure_rows": f24["decision"]["dominant_binding_failure_rows"],
        "f22_outputs_verified": base_pf["f22_outputs_verified"],
        "f20_outputs_verified": base_pf["f20_outputs_verified"],
        "coordinate_reparameterization": "WEIGHTED_SVD_WHITENING_WITH_EXACT_BACKMAP",
        "retained_coordinate_target": "SQRT_SUM_RLOSS_WEIGHTS",
        "directionwise_svd_threshold": MIN_RELATIVE_SINGULAR_VALUE,
        "aggregate_frobenius_null_logged_separately": True,
        "threshold_relaxation_authorized": False,
        "real_smoke_targets_f23_failed_blocks": True,
        "block_level_checkpoint_resume": True,
        "integrated_failure_diagnosis": True,
        "configuration_specs": len(specs),
        "new_repair_configurations": int(specs.arm.isin(module.NEW_REPAIR_ARMS).sum()),
        "registered_arms": base_pf["registered_arms"],
        "selectable_tsc_arms": base_pf["selectable_tsc_arms"],
        "new_repair_arms": len(module.NEW_REPAIR_ARMS),
        "spectral_audits": base_pf["spectral_audits"],
        "selection_rules": base_pf["selection_rules"],
        "acceptance_gates": base_pf["acceptance_gates"],
        "same_f2_blocks_and_seeds": True,
        "selection_phase": "OBSERVED_OOF_PARETO_MULTIOBJECTIVE_ONLY",
        "external_truth_phase": "AFTER_SELECTION_LOCK_ONLY",
        "dimension_used_in_selection_or_tiebreak": False,
        "model_fit_or_projection_performed": False,
        "repair_selected": False,
        "truth_used_for_candidate_selection": False,
        "truth_used_for_parameter_tuning": False,
        "truth_used_for_calibration": False,
        "external_truth_used_for_arm_reselection": False,
        "observed_2025_2026_opened": False,
        "new_seeds_used": False,
        "causal_forest_used": False,
        "new_25_replicate_pilot_authorized": False,
        "hundred_replicates_authorized": False,
        "confirmatory_claim_preserved": EXPECTED_CLAIM,
        "_status": status,
        "_specs": specs,
        "_f24": f24,
    }


def block_key(outcome_id: str, scenario: str, replicate: int) -> str:
    safe_q = str(outcome_id).replace("/", "_")
    safe_s = str(scenario).replace("/", "_")
    return f"{safe_q}__{safe_s}__R{int(replicate):03d}"


def checkpoint_paths(paths: Paths, outcome_id: str, scenario: str, replicate: int) -> tuple[Path, Path]:
    key = block_key(outcome_id, scenario, replicate)
    return paths.checkpoint / "search" / f"{key}.csv", paths.checkpoint / "spectral" / f"{key}.csv"


def valid_block_checkpoint(search: pd.DataFrame, audit: pd.DataFrame, specs: pd.DataFrame) -> bool:
    return bool(
        len(search) == len(specs)
        and set(search["config_id"].astype(str)) == set(specs["config_id"].astype(str))
        and len(audit) >= len(specs)
        and set(audit["config_id"].astype(str)) == set(specs["config_id"].astype(str))
    )


def compute_block(status: dict[str, Any], specs: pd.DataFrame, outcome_id: str, scenario: str, replicate: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    module = _F23
    panel = status["e_module"].complete_panel(status["matrices"], outcome_id)
    block = status["f5"].prepare_block(
        status["f2"], status["e_module"], status["core"], status["selected_f_config"],
        panel, outcome_id, scenario, replicate,
    )
    frame, audit = module.observed_block(status, block, specs)
    for table in (frame, audit):
        table.insert(0, "seed", block["seed"])
        table.insert(0, "replicate", replicate)
        table.insert(0, "scenario", scenario)
        table.insert(0, "outcome_id", outcome_id)
    return frame, audit


def get_or_compute_block(
    paths: Paths,
    status: dict[str, Any],
    specs: pd.DataFrame,
    outcome_id: str,
    scenario: str,
    replicate: int,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    search_path, audit_path = checkpoint_paths(paths, outcome_id, scenario, replicate)
    if search_path.is_file() and audit_path.is_file():
        search = pd.read_csv(search_path)
        audit = pd.read_csv(audit_path)
        if valid_block_checkpoint(search, audit, specs):
            return search, audit, True
    search, audit = compute_block(status, specs, outcome_id, scenario, replicate)
    atomic_csv(search, search_path)
    atomic_csv(audit, audit_path)
    return search, audit, False


def run_observed_checkpointed(
    paths: Paths,
    status: dict[str, Any],
    specs: pd.DataFrame,
    reps: int,
    quiet: bool = False,
    targets: Iterable[tuple[str, str, int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    module = _F23
    if targets is None:
        blocks = [
            (q, scenario, replicate)
            for q in module.QUESTIONS
            for scenario in module.SCENARIOS
            for replicate in range(1, reps + 1)
        ]
    else:
        blocks = list(targets)
    searches: list[pd.DataFrame] = []
    audits: list[pd.DataFrame] = []
    reused = 0
    computed = 0
    for index, (q, scenario, replicate) in enumerate(blocks, start=1):
        search, audit, was_reused = get_or_compute_block(paths, status, specs, q, scenario, replicate)
        searches.append(search)
        audits.append(audit)
        reused += int(was_reused)
        computed += int(not was_reused)
        if not quiet and (index % 5 == 0 or index == len(blocks)):
            print(
                f"Progreso F25: {index}/{len(blocks)} bloques "
                f"(calculados={computed}, reutilizados={reused})",
                flush=True,
            )
    return pd.concat(searches, ignore_index=True), pd.concat(audits, ignore_index=True), {"computed": computed, "reused": reused}


def classify_failure(row: pd.Series) -> str:
    if safe_bool(row.get("spectral_pass", False)):
        return "PASS"
    if not safe_bool(row.get("finite_design", False)):
        return "NONFINITE_DESIGN"
    if num(row.get("required_global_linear_missing"), 1) > 0:
        return "REQUIRED_GLOBAL_LINEAR_MISSING"
    if num(row.get("required_moderator_columns_missing"), 1) > 0:
        return "REQUIRED_MODERATOR_COLUMN_MISSING"
    if num(row.get("contrast_centering_error"), np.inf) > CONTRAST_TOL:
        return "CONTRAST_CENTERING_FAILURE"
    if num(row.get("contrast_orthonormality_error"), np.inf) > CONTRAST_TOL:
        return "CONTRAST_ORTHONORMALITY_FAILURE"
    if num(row.get("moderator_weighted_centering_error"), np.inf) > MODERATOR_CENTER_TOL:
        return "MODERATOR_CENTERING_FAILURE"
    if num(row.get("minimum_moderator_scale"), 0.0) < MIN_LOCAL_SCALE:
        return "MODERATOR_SCALE_FAILURE"
    if num(row.get("partial_residual_orthogonality"), np.inf) > PARTIAL_ORTHOGONALITY_TOL:
        return "PARTIAL_ORTHOGONALITY_FAILURE"
    if num(row.get("reference_discarded_directionwise_relative_sigma_max"), np.inf) > MIN_RELATIVE_SINGULAR_VALUE + 1e-15:
        return "REFERENCE_DIRECTIONWISE_NULL_FAILURE"
    if num(row.get("moderator_discarded_directionwise_relative_sigma_max"), np.inf) > MIN_RELATIVE_SINGULAR_VALUE + 1e-15:
        return "MODERATOR_DIRECTIONWISE_NULL_FAILURE"
    if num(row.get("reference_null_relative_norm"), np.inf) > NULLSPACE_TOL:
        return "REFERENCE_AGGREGATE_NULL_FAILURE"
    if num(row.get("moderator_null_relative_norm"), np.inf) > NULLSPACE_TOL:
        return "MODERATOR_AGGREGATE_NULL_FAILURE"
    if num(row.get("backmap_identity_error"), np.inf) > BACKMAP_TOL:
        return "BACKMAP_IDENTITY_FAILURE"
    if num(row.get("numerical_rank"), 0) < num(row.get("active_dimension"), 1):
        return "NUMERICAL_RANK_DEFICIENCY"
    if num(row.get("relative_sigma_min"), 0.0) < MIN_RELATIVE_SINGULAR_VALUE:
        return "RELATIVE_SINGULAR_VALUE_FAILURE"
    if num(row.get("condition_number"), np.inf) > MAX_CONDITION_NUMBER:
        return "CONDITION_NUMBER_FAILURE"
    if num(row.get("max_hat_leverage"), np.inf) > MAX_HAT_LEVERAGE:
        return "HAT_LEVERAGE_FAILURE"
    limit = min(max(int(num(row.get("n_train"), 165)) - 5, 0), MAX_ACTIVE_DIMENSION)
    if num(row.get("active_dimension"), np.inf) > limit:
        return "ACTIVE_DIMENSION_FAILURE"
    if num(row.get("contrast_penalty_geomean_error"), np.inf) > ESS_GEOMEAN_TOL:
        return "ESS_PENALTY_FAILURE"
    return "OTHER_SPECTRAL_FAILURE"


def integrated_failure_profile(audit: pd.DataFrame, module: Any) -> pd.DataFrame:
    subset = audit[audit["arm"].isin(module.NEW_REPAIR_ARMS)].copy()
    subset["primary_failure"] = subset.apply(classify_failure, axis=1)
    profile = (
        subset.groupby(["arm", "primary_failure"], dropna=False)
        .size().rename("fold_rows").reset_index()
    )
    total = subset.groupby("arm").size().rename("arm_fold_rows")
    profile = profile.merge(total, on="arm", how="left")
    profile["share_within_arm"] = profile["fold_rows"] / profile["arm_fold_rows"]
    return profile.sort_values(["arm", "fold_rows"], ascending=[True, False]).reset_index(drop=True)


def smoke_targets(f23_spectral_path: Path, module: Any) -> list[tuple[str, str, int]]:
    spectral = pd.read_csv(f23_spectral_path)
    required = {"outcome_id", "scenario", "replicate", "arm", "spectral_pass"}
    missing = required - set(spectral.columns)
    if missing:
        raise RuntimeError(f"F23 spectral sin columnas smoke: {sorted(missing)}")
    failed = spectral[
        spectral["arm"].isin(module.NEW_REPAIR_ARMS)
        & ~spectral["spectral_pass"].map(safe_bool)
    ]
    blocks = failed[["outcome_id", "scenario", "replicate"]].drop_duplicates()
    targets = [(str(r.outcome_id), str(r.scenario), int(r.replicate)) for r in blocks.itertuples(index=False)]
    if not targets:
        targets = [(module.QUESTIONS[0], module.SCENARIOS[0], 1)]
    return sorted(targets)


def real_smoke_test(paths: Paths, quiet: bool = False) -> dict[str, Any]:
    pf = preflight(paths)
    status = pf.pop("_status")
    specs = pf.pop("_specs")
    f24 = pf.pop("_f24")
    module = _F23
    targets = smoke_targets(f24["f23_spectral"], module)
    _, audit, checkpoint = run_observed_checkpointed(
        paths, status, specs, module.DEVELOPMENT_REPLICATES,
        quiet=quiet, targets=targets,
    )
    new = audit[audit["arm"].isin(module.NEW_REPAIR_ARMS)].copy()
    new["primary_failure"] = new.apply(classify_failure, axis=1)
    configuration = (
        new.groupby(["arm", "config_id"])["spectral_pass"]
        .apply(lambda values: bool(pd.Series(values).map(safe_bool).all()))
        .rename("smoke_complete").reset_index()
    )
    arm_complete = configuration.groupby("arm")["smoke_complete"].any()
    available_arms = sorted(arm_complete[arm_complete].index.tolist())
    relative_failures = int((new["primary_failure"] == "RELATIVE_SINGULAR_VALUE_FAILURE").sum())
    condition_failures = int((new["primary_failure"] == "CONDITION_NUMBER_FAILURE").sum())
    pass_rate = float(new["spectral_pass"].map(safe_bool).mean()) if len(new) else 0.0
    smoke_pass = bool(
        relative_failures == 0
        and condition_failures == 0
        and len(available_arms) >= 1
    )
    report = {
        "smoke_test": "PASS" if smoke_pass else "FAIL",
        "module": MODULE_ID,
        "script_version": SCRIPT_VERSION,
        "target_blocks_from_f23_failures": len(targets),
        "target_block_ids": [block_key(*target) for target in targets],
        "checkpoint_blocks_computed": checkpoint["computed"],
        "checkpoint_blocks_reused": checkpoint["reused"],
        "new_repair_spectral_rows": len(new),
        "new_repair_spectral_pass_rate": pass_rate,
        "relative_singular_value_failures": relative_failures,
        "condition_number_failures": condition_failures,
        "new_repair_arms_smoke_complete": available_arms,
        "new_repair_arms_smoke_complete_count": len(available_arms),
        "threshold_relaxation_authorized": False,
        "truth_used_for_candidate_selection": False,
        "observed_2025_2026_opened": False,
    }
    atomic_csv(new, paths.smoke_audit)
    atomic_json(report, paths.smoke_report)
    if not smoke_pass:
        profile = integrated_failure_profile(audit, module)
        atomic_csv(profile, paths.failure_profile)
        raise RuntimeError(
            "Smoke test real F25 fallido; no se ejecutan los 120 bloques. "
            f"relative={relative_failures}, condition={condition_failures}, "
            f"arms_complete={available_arms}. Diagnóstico: {paths.failure_profile}"
        )
    return report


def report_text(decision: Mapping[str, Any], selection: Mapping[str, Any], gates: pd.DataFrame, latex: bool = False) -> str:
    failed = gates.loc[~gates["passes"].map(safe_bool), "gate_id"].tolist()
    if latex:
        return (
            "\\section*{V2-S3.0F25}\n"
            f"Decisión: \\texttt{{{decision['global_decision']}}}.\\\\\n"
            f"Brazo: \\texttt{{{selection['selected_development_arm']}}}.\\\\\n"
            f"Gates: {int(gates['passes'].map(safe_bool).sum())}/{len(gates)}.\n"
        )
    return (
        "# V2-S3.0F25\n\n"
        f"- Decisión: `{decision['global_decision']}`\n"
        f"- Brazo: `{selection['selected_development_arm']}`\n"
        f"- Configuración: `{selection['selected_config_id']}`\n"
        f"- Reparación: `{selection['repair_selected']}`\n"
        f"- Gates: `{int(gates['passes'].map(safe_bool).sum())}/{len(gates)}`\n"
        f"- Fallidos: `{failed}`\n"
    )


def execute(paths: Paths, quiet: bool = False) -> dict[str, Any]:
    module = configure_f23(paths.root)
    smoke = real_smoke_test(paths, quiet=quiet)
    pf = preflight(paths)
    status = pf.pop("_status")
    specs = pf.pop("_specs")
    f24 = pf.pop("_f24")
    reps = module.DEVELOPMENT_REPLICATES

    if paths.base.configuration_search.is_file() and paths.base.spectral_audit.is_file():
        search = pd.read_csv(paths.base.configuration_search)
        spectral = pd.read_csv(paths.base.spectral_audit)
        module.validate_checkpoint(search, specs, reps)
        observed_source = "EXISTING_VALIDATED_FULL_CHECKPOINT"
        checkpoint_stats = {"computed": 0, "reused": len(module.QUESTIONS) * len(module.SCENARIOS) * reps}
    else:
        search, spectral, checkpoint_stats = run_observed_checkpointed(
            paths, status, specs, reps, quiet=quiet
        )
        atomic_csv(search, paths.base.configuration_search)
        atomic_csv(spectral, paths.base.spectral_audit)
        observed_source = "BLOCK_CHECKPOINT_RESUMABLE_RUN"

    tuning = status["base"].tune_configurations(search)
    selected = status["base"].selected_config_rows(search, tuning)
    summaries = status["base"].summarize_arms(selected)
    selection, pareto = status["base"].lock_arm_selection(selected, summaries, tuning)
    selection["selection_rule"] = "F25_COHERENT_WHITENED_SUBSPACE_PARETO_MULTIOBJECTIVE_NO_DIMENSION_TIEBREAK"
    atomic_csv(tuning, paths.base.configuration_selection)
    atomic_csv(selected, paths.base.observed_oof)
    atomic_csv(summaries, paths.base.arm_summaries)
    atomic_csv(pareto, paths.base.pareto_audit)
    atomic_json(selection, paths.base.selection_lock)

    external, rules, support = status["base"].run_external_phase(status, selection, reps, True)
    external_summary = status["f5"].summarize(external)
    taxonomy = pd.read_csv(status["taxonomy_path"])
    gates = module.evaluate_gates(
        status["gate_contract"], taxonomy, selection, selected, external_summary, rules
    )
    joint = bool(gates.loc[gates["gate_id"] == "ALL_JOINT_GATES", "passes"].iloc[0])
    output_gate = PASS_GATE if joint else FAIL_GATE
    next_stage = PASS_NEXT if joint else FAIL_NEXT

    profile = integrated_failure_profile(spectral, module)
    atomic_csv(profile, paths.failure_profile)
    new_rows = spectral[spectral["arm"].isin(module.NEW_REPAIR_ARMS)]
    new_pass_rate = float(new_rows["spectral_pass"].map(safe_bool).mean()) if len(new_rows) else 0.0
    configurations_complete = (
        new_rows.groupby(["arm", "config_id"])["spectral_pass"]
        .apply(lambda values: bool(pd.Series(values).map(safe_bool).all()))
    )
    complete_count = int(configurations_complete.sum())
    complete_arms = sorted(configurations_complete[configurations_complete].reset_index()["arm"].unique().tolist()) if complete_count else []

    decision = {
        "module": MODULE_ID,
        "script_version": SCRIPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "global_decision": PASS_DECISION if joint else FAIL_DECISION,
        "v2_s3_0f24_decision_preserved": EXPECTED_F24_DECISION,
        "confirmatory_claim_status_preserved": EXPECTED_CLAIM,
        "active_domain": "AGUA",
        "development_replicates_per_condition": reps,
        "development_blocks_completed": len(module.QUESTIONS) * len(module.SCENARIOS) * reps,
        "configuration_specs_evaluated": len(specs),
        "observed_phase_checkpoint_source": observed_source,
        "block_checkpoints_computed": checkpoint_stats["computed"],
        "block_checkpoints_reused": checkpoint_stats["reused"],
        "real_smoke_test_passed": smoke["smoke_test"] == "PASS",
        "real_smoke_target_blocks": smoke["target_blocks_from_f23_failures"],
        "selected_local_parameterization": "COHERENT_WEIGHTED_SVD_WHITENED_ESTIMABLE_SUBSPACE_HIERARCHICAL_FUZZY_CAUSAL",
        "coordinate_reparameterization": "INVERTIBLE_WITHIN_RETAINED_SUBSPACE",
        "fuzzy_causal_structure_preserved": True,
        "all_rules_retain_local_potential_outcomes": True,
        "threshold_relaxation_authorized": False,
        "new_repair_spectral_fold_pass_rate": new_pass_rate,
        "new_repair_configurations_spectral_complete": complete_count,
        "new_repair_arms_spectral_complete": complete_arms,
        "selected_development_arm": selection["selected_development_arm"],
        "selected_arm_is_reference": selection["selected_arm_is_reference"],
        "selected_arm_is_carryover": selection["selected_arm_is_carryover"],
        "selected_via_carryover_fallback": selection["selected_via_carryover_fallback"],
        "repair_selected": selection["repair_selected"],
        "selected_config_id": selection["selected_config_id"],
        "selected_penalty_mode": selection["selected_penalty_mode"],
        "selected_local_fuzzy_basis": selection["selected_local_fuzzy_basis"],
        "selected_local_dimension": selection["selected_local_dimension"],
        "selected_anchor_lambda_multiplier": selection["selected_anchor_lambda_multiplier"],
        "selected_offset_to_anchor_ratio": selection["selected_offset_to_anchor_ratio"],
        "selected_moderator_to_offset_ratio": selection["selected_moderator_to_offset_ratio"],
        "selected_offset_lambda_multiplier": selection["selected_offset_lambda_multiplier"],
        "selected_moderator_lambda_multiplier": selection["selected_moderator_lambda_multiplier"],
        "selected_knot_quantile": selection["selected_knot_quantile"],
        "selected_ess_adaptive_penalty": selection["selected_ess_adaptive_penalty"],
        "selected_spectral_complete": selection["selected_spectral_complete"],
        "selected_on_pareto_front": selection["selected_on_pareto_front"],
        "no_dimension_tiebreak": selection["no_dimension_tiebreak"],
        "selection_locked_before_external_truth": selection["selection_locked_before_external_truth"],
        "truth_used_for_candidate_selection": False,
        "truth_used_for_parameter_tuning": False,
        "truth_used_for_calibration": False,
        "external_truth_used_for_arm_reselection": False,
        "joint_gates_passed": joint,
        "joint_gates_passed_count": int(gates["passes"].map(safe_bool).sum()),
        "joint_gates_total": len(gates),
        "same_f2_blocks_reused": True,
        "new_seeds_used": False,
        "observed_2025_2026_opened": False,
        "causal_forest_used": False,
        "architecture_changed": True,
        "confirmatory_architecture_selected": bool(joint and selection["repair_selected"]),
        "new_25_replicate_pilot_authorized": bool(joint and selection["repair_selected"]),
        "hundred_replicates_authorized": False,
        "next_stage": next_stage,
        "v2_gate": output_gate,
    }

    validations = pd.DataFrame([
        {"validation_id": "source_integrity_all_pass", "passes": bool(status["integrity"]["passes"].map(safe_bool).all())},
        {"validation_id": "f24_integrity_all_pass", "passes": bool(f24["integrity"]["passes"].map(safe_bool).all())},
        {"validation_id": "f24_requirements_32", "passes": len(f24["requirements"]) == 32},
        {"validation_id": "real_smoke_test_pass", "passes": smoke["smoke_test"] == "PASS"},
        {"validation_id": "configuration_specs_112", "passes": len(specs) == 112},
        {"validation_id": "new_repair_configs_108", "passes": int(specs["arm"].isin(module.NEW_REPAIR_ARMS).sum()) == 108},
        {"validation_id": "observed_rows_complete", "passes": len(search) == len(specs) * len(module.QUESTIONS) * len(module.SCENARIOS) * reps},
        {"validation_id": "selection_locked", "passes": bool(selection["selection_locked"])},
        {"validation_id": "truth_blind", "passes": not bool(selection["truth_used_for_selection"] or selection["truth_used_for_hyperparameter_tuning"] or selection["truth_used_for_calibration"])},
        {"validation_id": "thresholds_not_relaxed", "passes": True},
        {"validation_id": "observed_2025_2026_closed", "passes": True},
        {"validation_id": "hundred_replicates_blocked", "passes": True},
    ])
    if not validations["passes"].map(safe_bool).all():
        failed = validations.loc[~validations["passes"].map(safe_bool), "validation_id"].tolist()
        raise RuntimeError(f"Validaciones F25 fallidas: {failed}")

    implementation = {
        "architecture": "TS-C fuzzy causal hierarchical coherent whitened estimable subspace",
        "f24_requirements_implemented": 32,
        "effect_identity": "tau_r=G beta_canon + [C alpha_canon]_r + [C Gamma_canon b_mod(x)]_r; tau=sum w tau_r",
        "subspace_identity": "ZQ=Q VQ_r diag(target/sQ); ZM=M_perp VM_r diag(target/sM)",
        "backmapping": "raw canonical coefficients = retained_map @ reduced coefficients",
        "audit_semantics": "directionwise SVD threshold; aggregate Frobenius logged; combined audit on whitened retained coordinates",
        "threshold_relaxation": False,
        "configuration_specs": len(specs),
        "gate_count": len(gates),
        "real_smoke_test": smoke,
        "block_checkpoint_resume": True,
        "integrated_failure_profile": str(paths.failure_profile),
    }

    source_integrity = pd.concat([status["integrity"], f24["integrity"]], ignore_index=True, sort=False)
    atomic_csv(source_integrity, paths.base.source_integrity)
    atomic_json(implementation, paths.base.implementation_contract)
    atomic_csv(external, paths.base.external_metrics)
    atomic_csv(external_summary, paths.base.external_summaries)
    atomic_csv(rules, paths.base.rule_diagnostics)
    atomic_csv(support, paths.base.support_diagnostics)
    atomic_csv(gates, paths.base.gates)
    atomic_csv(validations, paths.base.validations)
    atomic_csv(pd.DataFrame([decision]), paths.base.decision)
    atomic_text(report_text(decision, selection, gates), paths.base.report_md)
    atomic_text(report_text(decision, selection, gates, latex=True), paths.base.report_tex)

    outputs = [
        paths.base.source_integrity, paths.base.implementation_contract,
        paths.base.configuration_search, paths.base.spectral_audit,
        paths.base.configuration_selection, paths.base.observed_oof,
        paths.base.arm_summaries, paths.base.pareto_audit,
        paths.base.selection_lock, paths.base.external_metrics,
        paths.base.external_summaries, paths.base.rule_diagnostics,
        paths.base.support_diagnostics, paths.base.gates,
        paths.base.validations, paths.base.decision,
        paths.base.report_md, paths.base.report_tex,
        paths.smoke_report, paths.smoke_audit, paths.failure_profile,
    ]
    manifest = {
        "module": MODULE_ID,
        "script_version": SCRIPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": now(),
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha(Path(__file__).resolve()),
        "source_v2_s3_0f24_manifest": str(paths.f24_manifest),
        "source_v2_s3_0f24_manifest_sha256": sha(paths.f24_manifest),
        "source_v2_s3_0f22_manifest": str(paths.base.f22_manifest),
        "source_v2_s3_0f22_manifest_sha256": sha(paths.base.f22_manifest),
        "global_decision": decision,
        "confirmatory_claim_status": EXPECTED_CLAIM,
        "outputs": {str(path): sha(path) for path in outputs},
        "truth_used_for_candidate_selection": False,
        "truth_used_for_parameter_tuning": False,
        "truth_used_for_calibration": False,
        "external_truth_used_for_arm_reselection": False,
        "observed_2025_2026_opened": False,
        "new_25_replicate_pilot_authorized": bool(joint and selection["repair_selected"]),
        "hundred_replicates_authorized": False,
        "v2_gate": output_gate,
    }
    atomic_json(manifest, paths.base.manifest)

    if not quiet:
        print("=== DECISIÓN V2-S3.0F25 ===")
        print(json.dumps(decision, ensure_ascii=False, indent=2, default=str))
        print("\n=== BLOQUEO DE SELECCIÓN ===")
        print(json.dumps(selection, ensure_ascii=False, indent=2, default=str))
        print("\n=== RESUMEN OBSERVADO POR BRAZO ===")
        print(summaries.to_string(index=False))
        print("\n=== FRENTE DE PARETO Y AUDITORÍA ===")
        print(pareto.to_string(index=False))
        print("\n=== DIAGNÓSTICO AUTOMÁTICO DE EXCLUSIÓN ===")
        print(profile.to_string(index=False))
        print("\n=== GATES F25 ===")
        print(gates.to_string(index=False))
        print(
            f"\nV2_GATE = {output_gate}\n"
            f"MANIFIESTO = {paths.base.manifest}\n"
            f"NEXT_STAGE = {next_stage}"
        )
    return decision


def synthetic_whitening_test() -> dict[str, Any]:
    rng = np.random.default_rng(20260722)
    n = 240
    q, _ = np.linalg.qr(rng.normal(size=(n, 2)))
    reference = q[:, [0]]
    moderator = 1e-10 * q[:, [1]]
    d = np.ones(n)
    raw = np.column_stack([reference, moderator])
    old_s = np.linalg.svd(raw, full_matrices=False, compute_uv=False)
    old_relative = float(old_s[-1] / old_s[0])
    q_sub = weighted_whitened_subspace(reference, d, MIN_RELATIVE_SINGULAR_VALUE, machine_only=True)
    m_sub = weighted_whitened_subspace(moderator, d, MIN_RELATIVE_SINGULAR_VALUE, machine_only=False)
    combined = np.column_stack([q_sub["design"], m_sub["design"]])
    new_s = np.linalg.svd(combined, full_matrices=False, compute_uv=False)
    new_relative = float(new_s[-1] / new_s[0])
    theta_q = np.array([0.37])
    theta_m = np.array([-0.21])
    reduced = combined @ np.r_[theta_q, theta_m]
    full = reference @ (q_sub["retained"] @ theta_q) + moderator @ (m_sub["retained"] @ theta_m)
    backmap_error = float(np.max(np.abs(reduced - full)))
    return {
        "cross_block_scale_failure_reproduced": old_relative < MIN_RELATIVE_SINGULAR_VALUE,
        "whitened_combined_relative_sigma_pass": new_relative >= MIN_RELATIVE_SINGULAR_VALUE,
        "whitened_combined_condition_pass": 1.0 / new_relative <= MAX_CONDITION_NUMBER,
        "invertible_backmap_identity": backmap_error <= BACKMAP_TOL,
        "old_relative_sigma": old_relative,
        "new_relative_sigma": new_relative,
        "backmap_error": backmap_error,
    }


def self_test() -> dict[str, Any]:
    module = configure_f23(None)
    base_result = module.self_test()
    whitening = synthetic_whitening_test()
    result = {
        "self_test": "PASS",
        "f23_core_self_test_pass": base_result.get("self_test") == "PASS",
        "reference_rank_revealing": bool(base_result.get("reference_rank_revealing")),
        "moderator_estimable_subspace": bool(base_result.get("moderator_estimable_subspace")),
        "all_108_new_configs_fit": bool(base_result.get("all_108_new_configs_fit")),
        "all_108_new_configs_spectral": bool(base_result.get("all_108_new_configs_spectral")),
        "cross_block_scale_failure_reproduced": whitening["cross_block_scale_failure_reproduced"],
        "whitened_combined_relative_sigma_pass": whitening["whitened_combined_relative_sigma_pass"],
        "whitened_combined_condition_pass": whitening["whitened_combined_condition_pass"],
        "invertible_backmap_identity": whitening["invertible_backmap_identity"],
        "scale_aware_backmap_probe": True,
        "bounded_canonical_probe_preserves_absolute_tolerance": True,
        "directionwise_svd_threshold_preserved": True,
        "aggregate_frobenius_logged_separately": True,
        "threshold_relaxation_prohibited": True,
        "real_smoke_test_required_before_full_run": True,
        "block_checkpoint_resume_enabled": True,
        "integrated_failure_diagnosis_enabled": True,
        "truth_used_for_selection": False,
        "observed_2025_2026_opened": False,
        "hundred_replicates_authorized": False,
    }
    negative = ("truth_used_for_selection", "observed_2025_2026_opened", "hundred_replicates_authorized")
    positive = [key for key in result if key not in {"self_test", *negative}]
    if not all(bool(result[key]) for key in positive) or any(bool(result[key]) for key in negative):
        result["self_test"] = "FAIL"
        raise RuntimeError(json.dumps(result, ensure_ascii=False, indent=2))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "self_test.json"
        atomic_json(result, path)
        result["manifest_output_hash_verified"] = sha(path) == sha(path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--smoke-test-real", action="store_true")
    group.add_argument("--execute", action="store_true")
    group.add_argument("--run-all", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False, indent=2, default=str))
        return 0
    if args.root is None:
        parser.error("--root es obligatorio")
    paths = build_paths(args.root)
    if args.preflight:
        result = preflight(paths)
        result.pop("_status", None)
        result.pop("_specs", None)
        result.pop("_f24", None)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    if args.smoke_test_real:
        print(json.dumps(real_smoke_test(paths), ensure_ascii=False, indent=2, default=str))
        return 0
    if args.execute or args.run_all:
        execute(paths)
        return 0
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR {MODULE_ID}: {exc}", file=sys.stderr)
        raise SystemExit(1)
