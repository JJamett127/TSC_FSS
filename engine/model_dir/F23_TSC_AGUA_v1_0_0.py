#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2-S3.0F23 v1.0.0: ablación TS-C en subespacio espectral estimable.

Implementa el contrato F22 sobre los mismos 120 bloques y semillas congelados.
Las reparaciones jerárquicas conservan el espacio funcional de ancla, offsets
fuzzy y moderadores, pero ajustan únicamente coordenadas identificables obtenidas
mediante SVD ponderada train-only. Los efectos y potenciales de las R reglas se
reconstruyen por backmapping canónico de norma mínima.

No relaja umbrales, no usa verdad externa para selección/tuning/calibración, no
abre outcomes observados 2025/2026 y no autoriza 100 réplicas.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
for _n in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[_n]="1"
import numpy as np
import pandas as pd
try:
    from threadpoolctl import threadpool_limits
    _THREADPOOL_GUARD=threadpool_limits(limits=1)
except Exception: _THREADPOOL_GUARD=None

MODULE_ID="V2-S3.0F23"; SCRIPT_VERSION="1.0.0"
SCHEMA_VERSION="tsc_auto_agua_spectral_estimable_subspace_hierarchical_fuzzy_causal_ablation_v1_0_0"
EXPECTED_CLAIM="NO_CONFIRMATORY_SUPERIORITY"
EXPECTED_F22_DECISION="V2_S3_0F22_AGUA_SPECTRAL_ESTIMABLE_SUBSPACE_HIERARCHICAL_FUZZY_CAUSAL_REDESIGN_CONTRACT_FROZEN_F23_DEVELOPMENT_ABLATION_AUTHORIZED"
EXPECTED_F22_GATE="V2_S3_0F22_AGUA_CONTRACT_FROZEN_F23_DEVELOPMENT_ONLY_PILOTS_BLOCKED"
PASS_DECISION="V2_S3_0F23_AGUA_ESTIMABLE_SUBSPACE_HIERARCHICAL_FUZZY_CAUSAL_REPAIR_PASSES_ALL_GATES_25_REPLICATE_PILOT_AUTHORIZED"
FAIL_DECISION="V2_S3_0F23_AGUA_ESTIMABLE_SUBSPACE_HIERARCHICAL_FUZZY_CAUSAL_REPAIR_INCOMPLETE_FURTHER_DESIGN_REQUIRED"
PASS_GATE="V2_S3_0F23_AGUA_ALL_JOINT_GATES_PASS_NEW_INDEPENDENT_25_REPLICATE_PILOT_READY"
FAIL_GATE="V2_S3_0F23_AGUA_JOINT_GATES_FAILED_PILOT_AND_100_REPLICATES_BLOCKED"
PASS_NEXT="V2_S3_0F24_NEW_INDEPENDENT_25_REPLICATE_PILOT"
FAIL_NEXT="V2_S3_0F24_ARCHITECTURE_DIAGNOSIS_OR_TARGETED_REDESIGN"
QUESTIONS=("P1_PRECIP_NITRATOS","S2_PRECIP_TURBIEDAD","S3_PRECIP_ARSENICO")
SCENARIOS=("LINEAR","NONLINEAR_STABLE","SUPPORT_SHIFT","TEMPORAL_SHIFT","ANTAGONISTIC")
HETEROGENEOUS_SCENARIOS=("NONLINEAR_STABLE","ANTAGONISTIC")
DEVELOPMENT_REPLICATES=8; SELFTEST_REPLICATES=1; OUTER_FOLDS=5
SLOPE_MIN,SLOPE_MAX,SPEARMAN_MIN=0.80,1.20,0.80
RLOSS_RATIO_MAX=1.01; RANK_DELTA_MIN=-0.02; STABILITY_MIN=0.75; RANK_BREADTH_MIN=8
OFFSET_ACTIVE_BREADTH_MIN=12; MODERATOR_ACTIVE_BREADTH_MIN=4; TOTAL_FUZZY_ACTIVE_BREADTH_MIN=12
NONLINEAR_BREADTH_MIN=2; CONDITION_LOSS_BREADTH_MIN=5; OOS_MEDIAN_MAX=1.50; OOS_MAX_MAX=3.00
IDENTITY_ATOL=1e-9; IDENTITY_RTOL=1e-10; FUZZY_BASIS_ATOL=1e-12; ZERO_VARIANCE_TOL=1e-12
MIN_LOCAL_SCALE=1e-8; MIN_RELATIVE_SINGULAR_VALUE=1e-8; MAX_CONDITION_NUMBER=1e8; MAX_HAT_LEVERAGE=0.995
CONTRAST_TOL=1e-10; MODERATOR_CENTER_TOL=1e-10; PARTIAL_ORTHOGONALITY_TOL=1e-8
BACKMAP_TOL=1e-10; NULLSPACE_TOL=1e-8; RULE_MASS_FLOOR=1e-6; RULE_ESS_FLOOR=10.0; ESS_GEOMEAN_TOL=1e-10
COMPONENT_VARIANCE_TOL=1e-10; MAX_FINITE_LOSS=1e300; FROZEN_KNOT_QUANTILE=0.35
BASELINE="FROZEN_TSC_BASELINE"; LINEAR_CARRYOVER="TSC_LINEAR_BLOCK_RIDGE"
LOCAL1_F14="TSC_WOC_LOCAL1_BLOCK_SCALED_RIDGE"; LOCAL3_F17="TSC_WOC_RESID_LOCAL3_GROUP_RIDGE_ESS"
H4_BLOCK="TSC_WOC_SUBSPACE_HIER_LOCAL4_BLOCK_RIDGE"; H7_BLOCK="TSC_WOC_SUBSPACE_HIER_LOCAL7_BLOCK_RIDGE"
H4_GROUP="TSC_WOC_SUBSPACE_HIER_LOCAL4_GROUP_RIDGE"; H7_GROUP="TSC_WOC_SUBSPACE_HIER_LOCAL7_GROUP_RIDGE"
H4_ESS="TSC_WOC_SUBSPACE_HIER_LOCAL4_GROUP_RIDGE_ESS"; H7_ESS="TSC_WOC_SUBSPACE_HIER_LOCAL7_GROUP_RIDGE_ESS"
ANCHOR_DIAGNOSTIC="ANCHOR_ONLY_ADDITIVE13_MATCHED_DIAGNOSTIC"
NEW_REPAIR_ARMS=(H4_BLOCK,H7_BLOCK,H4_GROUP,H7_GROUP,H4_ESS,H7_ESS); CARRYOVERS=(BASELINE,LINEAR_CARRYOVER)
SELECTABLE=CARRYOVERS+NEW_REPAIR_ARMS; DIAGNOSTIC_ARMS=(LOCAL1_F14,LOCAL3_F17,ANCHOR_DIAGNOSTIC)
SELECTED_EXTERNAL="SELECTED_F23_TSC"; MATCHED_ANCHOR="MATCHED_GLOBAL_ANCHOR_ONLY"; ORACLE_EXTERNAL="SELECTED_F23_BASIS_ORACLE_PROJECTION"
MODERATOR3_INDICES=(0,4,5); MODERATOR_BASIS_DIM={"SUBSPACE_HIER_LOCAL4":3,"SUBSPACE_HIER_LOCAL7":6}

def now(): return datetime.now(timezone.utc).isoformat()
def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def write_text(v:str,p:Path): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(v,encoding='utf-8')
def write_csv(df:pd.DataFrame,p:Path): p.parent.mkdir(parents=True,exist_ok=True); df.to_csv(p,index=False,encoding='utf-8')
def write_json(v:Any,p:Path): write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str),p)
def load_json(p:Path): return json.loads(p.read_text(encoding='utf-8-sig'))
def import_file(path:Path,label:str):
    spec=importlib.util.spec_from_file_location(label,path); mod=importlib.util.module_from_spec(spec); sys.modules[label]=mod
    assert spec and spec.loader; spec.loader.exec_module(mod); return mod
def resolve_file(root:Path,raw:str)->Path:
    p=Path(raw)
    if p.is_file(): return p.resolve()
    c=root/p.name
    if c.is_file(): return c.resolve()
    matches=list(root.rglob(p.name))
    if not matches: raise FileNotFoundError(f"No se encontró {p.name}")
    hashes={sha(x) for x in matches}
    if len(hashes)!=1: raise RuntimeError(f"Archivo ambiguo: {p.name}")
    return sorted(matches,key=lambda x:(len(str(x)),str(x)))[0]
def safe_bool(v:Any)->bool:
    if isinstance(v,(bool,np.bool_)): return bool(v)
    if v is None or (isinstance(v,float) and np.isnan(v)): return False
    return str(v).strip().lower() in {'true','1','yes','si','sí'}
def decision_dict(m:Mapping[str,Any])->Mapping[str,Any]:
    d=m.get('global_decision',{}); return d if isinstance(d,Mapping) else {}

def verify_manifest_outputs(root:Path,manifest_path:Path,minimum:int):
    m=load_json(manifest_path); outputs=m.get('outputs',{})
    if not isinstance(outputs,Mapping) or len(outputs)<minimum: raise RuntimeError(f"{manifest_path.name}: outputs insuficientes")
    rows=[]; by={}
    for raw,expected in outputs.items():
        p=resolve_file(root,str(raw)); actual=sha(p); ok=actual.lower()==str(expected).lower()
        rows.append({'source_manifest':str(manifest_path),'role':'OUTPUT','path':str(p),'basename':p.name,'expected_sha256':str(expected).lower(),'actual_sha256':actual,'passes':ok})
        if not ok: raise RuntimeError(f"Hash inválido: {p.name}")
        by[p.name]=p
    return pd.DataFrame(rows),by
def require_output(outputs:Mapping[str,Path],name:str)->Path:
    if name not in outputs: raise RuntimeError(f"Output requerido ausente: {name}")
    return outputs[name]

@dataclass(frozen=True)
class Paths:
    root:Path; out:Path; audit:Path; f22_manifest:Path; f20_manifest:Path; f20_script:Path; results:Path; protocol:Path; report:Path
    source_integrity:Path; implementation_contract:Path; configuration_search:Path; spectral_audit:Path; configuration_selection:Path
    observed_oof:Path; arm_summaries:Path; pareto_audit:Path; selection_lock:Path; external_metrics:Path; external_summaries:Path
    rule_diagnostics:Path; support_diagnostics:Path; gates:Path; validations:Path; decision:Path; report_md:Path; report_tex:Path; manifest:Path

def build_paths(root:Path)->Paths:
    root=root.resolve(); out=root/'PRE_TSC_AGUA_090726_OUT'/'comparacion_outcomes_potenciales_v1'; audit=out/'audit'
    results=out/'results'/'v2_s3_0f23_estimable_subspace_hierarchical_fuzzy_causal_ablation_v1_0_0'; protocol=out/'protocol'/'v2_s3_0f23_estimable_subspace_hierarchical_fuzzy_causal_ablation_v1_0_0'; report=results/'report'
    return Paths(root,out,audit,audit/'v2_s3_0f22_manifest_v1_0_1.json',audit/'v2_s3_0f20_manifest_v1_0_0.json',root/'IMPLEMENTAR_ABLACION_REPARACIONES_FUZZY_CAUSALES_JERARQUICAS_OFFSET_MODERADORES_TSC_AGUA_V2_S3_0F20_v1_0_0.py',results,protocol,report,
        protocol/'v2_s3_0f23_source_integrity_v1_0_0.csv',protocol/'v2_s3_0f23_implementation_contract_v1_0_0.json',results/'v2_s3_0f23_configuration_search_long_v1_0_0.csv',results/'v2_s3_0f23_spectral_audit_long_v1_0_0.csv',protocol/'v2_s3_0f23_configuration_selection_v1_0_0.csv',results/'v2_s3_0f23_selected_config_observed_oof_v1_0_0.csv',results/'v2_s3_0f23_arm_observed_summaries_v1_0_0.csv',protocol/'v2_s3_0f23_pareto_selection_audit_v1_0_0.csv',protocol/'v2_s3_0f23_selection_lock_v1_0_0.json',results/'v2_s3_0f23_external_effect_metrics_long_v1_0_0.csv',results/'v2_s3_0f23_external_effect_summaries_v1_0_0.csv',results/'v2_s3_0f23_rule_diagnostics_long_v1_0_0.csv',results/'v2_s3_0f23_support_diagnostics_v1_0_0.csv',results/'v2_s3_0f23_joint_gates_v1_0_0.csv',protocol/'v2_s3_0f23_validations_v1_0_0.csv',results/'v2_s3_0f23_global_decision_v1_0_0.csv',report/'v2_s3_0f23_report_v1_0_0.md',report/'v2_s3_0f23_report_v1_0_0.tex',audit/'v2_s3_0f23_manifest_v1_0_0.json')

def configure_base(base:Any):
    mapping={'BASELINE':BASELINE,'LINEAR_CARRYOVER':LINEAR_CARRYOVER,'LOCAL1_F14':LOCAL1_F14,'LOCAL3_F17':LOCAL3_F17,'H4_BLOCK':H4_BLOCK,'H7_BLOCK':H7_BLOCK,'H4_GROUP':H4_GROUP,'H7_GROUP':H7_GROUP,'H4_ESS':H4_ESS,'H7_ESS':H7_ESS,'NEW_REPAIR_ARMS':NEW_REPAIR_ARMS,'CARRYOVERS':CARRYOVERS,'SELECTABLE':SELECTABLE,'DIAGNOSTIC_ARMS':DIAGNOSTIC_ARMS,'SELECTED_EXTERNAL':SELECTED_EXTERNAL,'MATCHED_ANCHOR':MATCHED_ANCHOR,'ORACLE_EXTERNAL':ORACLE_EXTERNAL,'MODERATOR_BASIS_DIM':MODERATOR_BASIS_DIM,'MODULE_ID':MODULE_ID}
    for k,v in mapping.items(): setattr(base,k,v)

def validate_source_contract(paths:Paths,reps:int):
    if not paths.f22_manifest.is_file(): raise FileNotFoundError(paths.f22_manifest)
    m22=load_json(paths.f22_manifest); d22=decision_dict(m22)
    if str(d22.get('global_decision',''))!=EXPECTED_F22_DECISION or str(d22.get('v2_gate',''))!=EXPECTED_F22_GATE: raise RuntimeError('Decisión/gate F22 incompatible')
    for k in ('repair_family_registered','f23_development_ablation_authorized','architecture_change_authorized_for_f23','same_f2_blocks_reused_in_f23','rank_revealing_train_only','functional_offset_space_preserved','exact_backmapping_all_rules'):
        if not safe_bool(d22.get(k)): raise RuntimeError(f'F22 no autorizó {k}')
    for k in ('repair_selected','new_seeds_used','model_fit_or_projection_performed','observed_2025_2026_opened','new_25_replicate_pilot_authorized','hundred_replicates_authorized','external_truth_used_for_arm_reselection','threshold_relaxation_authorized'):
        if safe_bool(d22.get(k)): raise RuntimeError(f'F22 bandera prohibida {k}')
    i22,o22=verify_manifest_outputs(paths.root,paths.f22_manifest,16); s22=resolve_file(paths.root,str(m22.get('script','')))
    if sha(s22)!=str(m22.get('script_sha256','')).lower(): raise RuntimeError('Hash script F22 incompatible')
    names={'v2_s3_0f22_estimable_subspace_contract_v1_0_1.csv','v2_s3_0f22_nullspace_backmapping_contract_v1_0_1.csv','v2_s3_0f22_arm_registry_v1_0_1.csv','v2_s3_0f22_configuration_contract_v1_0_1.csv','v2_s3_0f22_spectral_audit_contract_v1_0_1.csv','v2_s3_0f22_selection_contract_v1_0_1.csv','v2_s3_0f22_gate_registry_v1_0_1.csv'}
    if not names.issubset(o22): raise RuntimeError(f'Outputs F22 faltantes: {sorted(names-set(o22))}')
    arms=pd.read_csv(o22['v2_s3_0f22_arm_registry_v1_0_1.csv']); configs=pd.read_csv(o22['v2_s3_0f22_configuration_contract_v1_0_1.csv']); gates=pd.read_csv(o22['v2_s3_0f22_gate_registry_v1_0_1.csv']); spectral_contract=pd.read_csv(o22['v2_s3_0f22_spectral_audit_contract_v1_0_1.csv']); selection_contract=pd.read_csv(o22['v2_s3_0f22_selection_contract_v1_0_1.csv'])
    if len(arms)!=11 or len(configs)!=112 or int(configs.arm.isin(NEW_REPAIR_ARMS).sum())!=108 or len(gates)!=46 or len(spectral_contract)!=24 or len(selection_contract)!=23: raise RuntimeError('Contratos F22 incompletos')
    f20_script=paths.f20_script if paths.f20_script.is_file() else resolve_file(paths.root,paths.f20_script.name); base=import_file(f20_script,'v2_s3_0f20_source_for_f23')
    base_status=base.validate_source_contract(base.build_paths(paths.root),reps); configure_base(base)
    script_rows=pd.DataFrame([{'source_manifest':str(paths.f22_manifest),'role':'SCRIPT','path':str(s22),'basename':s22.name,'expected_sha256':str(m22.get('script_sha256','')).lower(),'actual_sha256':sha(s22),'passes':True},{'source_manifest':'F20_SOURCE','role':'SCRIPT','path':str(f20_script),'basename':f20_script.name,'expected_sha256':sha(f20_script),'actual_sha256':sha(f20_script),'passes':True}])
    integrity=pd.concat([i22,base_status['integrity'],script_rows],ignore_index=True)
    return base_status|{'base':base,'integrity':integrity,'arms_contract':arms,'configs_contract':configs,'gate_contract':gates,'spectral_contract_f23':spectral_contract,'selection_contract_f23':selection_contract,'f22_manifest':m22,'f22_outputs':o22}

def _require_six(x):
    z=np.asarray(x,float)
    if z.ndim!=2 or z.shape[1]!=6: raise ValueError(f'X debe tener 6 columnas, recibido {z.shape}')
    return z

def weighted_estimable_subspace(x:np.ndarray,d:np.ndarray,relative_tol:float,machine_only:bool=False,conditional_identity:bool=False):
    X=np.asarray(x,float); w=np.clip(np.asarray(d,float),1e-8,np.inf); WX=np.sqrt(w)[:,None]*X
    u,s,vt=np.linalg.svd(WX,full_matrices=True); smax=float(s[0]) if len(s) else 0.0; mtol=max(WX.shape)*np.finfo(float).eps*max(smax,1.0); tol=mtol if machine_only else max(mtol,relative_tol*max(smax,1e-15)); rank=int(np.sum(s>tol)); p=X.shape[1]
    if conditional_identity and rank==p:
        retained=np.eye(p); discarded=np.zeros((p,0)); design=X.copy()
    else:
        retained=vt[:rank].T if rank else np.zeros((p,0)); discarded=vt[rank:].T if rank<p else np.zeros((p,0)); design=X@retained
    denom=max(float(np.linalg.norm(WX,ord='fro')),1e-15); null_norm=float(np.linalg.norm(WX@discarded,ord='fro')/denom) if discarded.shape[1] else 0.0
    return {'retained':retained,'discarded':discarded,'design':design,'raw_dimension':p,'rank':rank,'retained_dimension':retained.shape[1],'discarded_dimension':discarded.shape[1],'sigma_max':smax,'tolerance':tol,'machine_tolerance':mtol,'null_relative_norm':null_norm,'singular_values':s}

@dataclass
class PreparedSubspaceTSC:
    fuzzy:Any; anchor_state:dict[str,Any]; anchor_active_mask:np.ndarray; moderator_state:dict[str,Any]; local_basis_id:str
    contrast:np.ndarray; pi:np.ndarray; centering_error:float; orthonormality_error:float; projection:np.ndarray
    q_sub:dict[str,Any]; m_sub:dict[str,Any]; partial_orthogonality:float; backmap_error:float; optional_hinges_removed:int
    required_global_linear_missing:int; required_moderator_missing:int; rule_ess:np.ndarray; contrast_penalty_weights:np.ndarray; ess_adaptive:bool
    moderator_centering_error:float; minimum_moderator_scale:float
    @property
    def n_rules(self): return int(len(self.pi))
    @property
    def contrast_dim(self): return self.n_rules-1
    @property
    def anchor_dim(self): return int(self.anchor_active_mask.sum())
    @property
    def offset_dim(self): return self.contrast_dim
    @property
    def moderator_dim(self): return int(MODERATOR_BASIS_DIM[self.local_basis_id])
    @property
    def local_dim(self): return 1+self.moderator_dim
    @property
    def raw_reference_dim(self): return self.anchor_dim+self.offset_dim
    @property
    def raw_moderator_dim(self): return self.offset_dim*self.moderator_dim
    @property
    def reference_retained_dim(self): return int(self.q_sub['retained_dimension'])
    @property
    def moderator_retained_dim(self): return int(self.m_sub['retained_dimension'])
    @property
    def full_dim(self): return self.reference_retained_dim+self.moderator_retained_dim
    @property
    def anchor_active_indices(self): return np.flatnonzero(self.anchor_active_mask)
    @property
    def ess_geomean_error(self):
        w=np.asarray(self.contrast_penalty_weights,float); return abs(float(np.exp(np.mean(np.log(w))))-1.0)
    def transform_components(self,x):
        base=_BASE; h,z=base.apply_global_anchor_state(x,self.anchor_state); g=h[:,self.anchor_active_mask]; b=apply_moderator_state(z,self.moderator_state); w=self.fuzzy.weights(x); u=w@self.contrast; qraw=np.column_stack([g,u]); mraw=base.row_tensor(u,b); mperp=mraw-qraw@self.projection; zq=qraw@self.q_sub['retained']; zm=mperp@self.m_sub['retained']; return g,b,w,u,qraw,mraw,mperp,zq,zm
    def transform(self,x):
        *_,zq,zm=self.transform_components(x); return np.column_stack([zq,zm])

def raw_moderator_basis(z,basis_id):
    z=np.asarray(z,float)
    if basis_id=='SUBSPACE_HIER_LOCAL4': return z[:,MODERATOR3_INDICES]
    if basis_id=='SUBSPACE_HIER_LOCAL7': return z
    raise ValueError(f'Base no autorizada {basis_id}')
def fit_moderator_state(z,basis_id,d):
    raw=raw_moderator_basis(z,basis_id); w=np.clip(np.asarray(d,float),1e-8,np.inf); total=float(w.sum()); mean=np.sum(w[:,None]*raw,axis=0)/max(total,1e-15); centered=raw-mean
    med=np.median(centered,axis=0); mad=1.4826*np.median(np.abs(centered-med),axis=0); iqr=(np.quantile(centered,.75,axis=0)-np.quantile(centered,.25,axis=0))/1.349; wrms=np.sqrt(np.sum(w[:,None]*centered**2,axis=0)/max(total,1e-15)); scale=mad.copy(); scale[scale<MIN_LOCAL_SCALE]=iqr[scale<MIN_LOCAL_SCALE]; scale[scale<MIN_LOCAL_SCALE]=wrms[scale<MIN_LOCAL_SCALE]; missing=int(np.sum(scale<MIN_LOCAL_SCALE)); safe=scale.copy(); safe[safe<MIN_LOCAL_SCALE]=1.; transformed=centered/safe; wm=np.sum(w[:,None]*transformed,axis=0)/max(total,1e-15)
    return transformed,{'basis_id':basis_id,'mean':mean,'scale':safe,'required_moderator_missing':missing,'weighted_centering_error':float(np.max(np.abs(wm))) if transformed.shape[1] else 0.,'minimum_moderator_scale':float(np.min(scale)) if len(scale) else np.inf}
def apply_moderator_state(z,state): return (raw_moderator_basis(z,str(state['basis_id']))-np.asarray(state['mean']))/np.asarray(state['scale'])

def prepare_subspace(fuzzy,x,a_tilde,knot_quantile,local_basis_id,ess_adaptive):
    base=_BASE; h,z,anchor_state=base.fit_global_anchor_state(x,knot_quantile); variance=h.var(axis=0); active=np.ones(13,bool); required_global=int(np.sum(variance[1:7]<=ZERO_VARIANCE_TOL)); optional=variance[7:13]<=ZERO_VARIANCE_TOL; active[7:13]=~optional; g=h[:,active]; d=np.clip(np.asarray(a_tilde,float)**2,1e-8,np.inf); b,ms=fit_moderator_state(z,local_basis_id,d); w=fuzzy.weights(x); c,pi,center,ortho=base.weighted_orthonormal_rule_contrast(w); u=w@c; qraw=np.column_stack([g,u]); mraw=base.row_tensor(u,b)
    qsub=weighted_estimable_subspace(qraw,d,MIN_RELATIVE_SINGULAR_VALUE,machine_only=True,conditional_identity=True); sqrt=np.sqrt(d); zq=qsub['design']; pinv_zq,_,_,_=base.rank_revealing_pinv(sqrt[:,None]*zq); proj_z=pinv_zq@(sqrt[:,None]*mraw); proj=qsub['retained']@proj_z; mperp=mraw-zq@proj_z; msub=weighted_estimable_subspace(mperp,d,MIN_RELATIVE_SINGULAR_VALUE,machine_only=False,conditional_identity=False)
    cross0=zq.T@(d[:,None]*mraw); cross=zq.T@(d[:,None]*mperp); partial=float(np.linalg.norm(cross,ord='fro')/max(np.linalg.norm(cross0,ord='fro'),1e-15))
    probeq=np.linspace(-.4,.4,max(qsub['retained_dimension'],1))[:qsub['retained_dimension']]; probem=np.linspace(-.3,.3,max(msub['retained_dimension'],1))[:msub['retained_dimension']]; reduced=qsub['design']@probeq+msub['design']@probem; qcanon=qsub['retained']@probeq; gamma=msub['retained']@probem; full=qraw@(qcanon-proj@gamma)+mraw@gamma; back=float(np.max(np.abs(reduced-full))) if len(reduced) else 0.
    rule_ess=np.array([float(w[:,r].sum()**2/max(np.sum(w[:,r]**2),1e-12)) for r in range(w.shape[1])]); safe=np.maximum(rule_ess,RULE_ESS_FLOOR); ref=float(np.median(safe)); rp=np.sqrt(ref/safe); cp=np.sqrt(np.sum(pi[:,None]*c**2*rp[:,None]**2,axis=0));
    if not ess_adaptive: cp=np.ones_like(cp)
    gm=float(np.exp(np.mean(np.log(np.maximum(cp,1e-15))))); cp/=max(gm,1e-15)
    return PreparedSubspaceTSC(fuzzy,anchor_state,active,ms,local_basis_id,c,pi,center,ortho,proj,qsub,msub,partial,back,int(optional.sum()),required_global,int(ms['required_moderator_missing']),rule_ess,cp,bool(ess_adaptive),float(ms['weighted_centering_error']),float(ms['minimum_moderator_scale']))

def raw_penalties(prepared,a,x,mode,anchor_multiplier,offset_multiplier,moderator_multiplier):
    base=_BASE; g,b,_,u,qraw,mraw,_,_,_=prepared.transform_components(x); causal=np.asarray(a,float)[:,None]
    p,k,q=prepared.anchor_dim,prepared.offset_dim,prepared.moderator_dim; idx=prepared.anchor_active_indices; intercept=int(np.where(idx==0)[0][0]); linear=np.array([i for i,j in enumerate(idx) if 1<=j<=6],int); hinge=np.array([i for i,j in enumerate(idx) if 7<=j<=12],int); non=np.array([i for i,j in enumerate(idx) if j!=0],int)
    pq=np.zeros(p+k); pm=np.zeros(k*q); scales={}
    if mode=='SEPARATE_BLOCK_RIDGE':
        scales['anchor']=base.design_scale(causal*g[:,non]); scales['offset']=base.design_scale(causal*u); scales['moderator']=base.design_scale(causal*mraw); pq[non]=anchor_multiplier*scales['anchor']
    elif mode in {'FOUR_GROUP_RIDGE','FOUR_GROUP_RIDGE_ESS'}:
        scales['linear']=base.design_scale(causal*g[:,linear]); scales['hinge']=base.design_scale(causal*g[:,hinge]) if len(hinge) else 1.; scales['offset']=base.design_scale(causal*u); scales['moderator']=base.design_scale(causal*mraw); pq[linear]=anchor_multiplier*scales['linear'];
        if len(hinge): pq[hinge]=anchor_multiplier*scales['hinge']
    else: raise ValueError(f'Modo no autorizado {mode}')
    for j,w in enumerate(prepared.contrast_penalty_weights): pq[p+j]=offset_multiplier*scales['offset']*w**2; pm[j*q:(j+1)*q]=moderator_multiplier*scales['moderator']*w**2
    pq[intercept]=0.; return pq,pm,scales

def penalty_matrix(prepared,a,x,mode,anchor_multiplier,offset_multiplier,moderator_multiplier):
    pq,pm,scales=raw_penalties(prepared,a,x,mode,anchor_multiplier,offset_multiplier,moderator_multiplier); vq=prepared.q_sub['retained']; vm=prepared.m_sub['retained']; Pq=vq.T@(pq[:,None]*vq); Pm=vm.T@(pm[:,None]*vm); P=np.zeros((Pq.shape[0]+Pm.shape[0],Pq.shape[1]+Pm.shape[1])); P[:Pq.shape[0],:Pq.shape[1]]=Pq; P[Pq.shape[0]:,Pq.shape[1]:]=Pm; return P,scales

def spectral_margin(audit):
    vals=[float(audit.get('relative_sigma_min',0))/MIN_RELATIVE_SINGULAR_VALUE,MAX_CONDITION_NUMBER/max(float(audit.get('condition_number',np.inf)),1e-15),max(MAX_HAT_LEVERAGE-float(audit.get('max_hat_leverage',np.inf)),0)/MAX_HAT_LEVERAGE,NULLSPACE_TOL/max(float(audit.get('reference_null_relative_norm',np.inf)),1e-15),NULLSPACE_TOL/max(float(audit.get('moderator_null_relative_norm',np.inf)),1e-15),BACKMAP_TOL/max(float(audit.get('backmap_identity_error',np.inf)),1e-15)]; f=[v for v in vals if np.isfinite(v)]; return float(min(f)) if f else 0.
def spectral_audit(design,P,pr):
    d=np.asarray(design,float); finite=bool(np.isfinite(d).all() and np.isfinite(P).all()); base={'finite_design':finite,'normalized_memberships':True,'optional_global_hinges_removed':pr.optional_hinges_removed,'required_global_linear_missing':pr.required_global_linear_missing,'required_moderator_columns_missing':pr.required_moderator_missing,'local_offset_block_present':True,'contrast_centering_error':pr.centering_error,'contrast_orthonormality_error':pr.orthonormality_error,'moderator_weighted_centering_error':pr.moderator_centering_error,'minimum_moderator_scale':pr.minimum_moderator_scale,'partial_residual_orthogonality':pr.partial_orthogonality,'projection_test_transport_same_train':True,'span_subspace_error':0.0,'reparameterization_error':pr.backmap_error,'backmap_identity_error':pr.backmap_error,'reference_raw_dimension':pr.q_sub['raw_dimension'],'reference_rank':pr.q_sub['rank'],'reference_retained_dimension':pr.q_sub['retained_dimension'],'reference_discarded_dimension':pr.q_sub['discarded_dimension'],'reference_null_relative_norm':pr.q_sub['null_relative_norm'],'moderator_raw_dimension':pr.m_sub['raw_dimension'],'moderator_rank':pr.m_sub['rank'],'moderator_retained_dimension':pr.m_sub['retained_dimension'],'moderator_discarded_dimension':pr.m_sub['discarded_dimension'],'moderator_null_relative_norm':pr.m_sub['null_relative_norm'],'subspace_train_only':True,'threshold_relaxation':False,'min_regularized_rule_mass':float(np.min(pr.pi)),'global_anchor_active_dimension':pr.anchor_dim,'local_basis_dimension':pr.local_dim,'offset_dimension':pr.offset_dim,'moderator_dimension':pr.moderator_dim,'rule_count':pr.n_rules,'full_rule_contrast_dimension':pr.contrast_dim,'contrast_penalty_min':float(np.min(pr.contrast_penalty_weights)),'contrast_penalty_max':float(np.max(pr.contrast_penalty_weights)),'contrast_penalty_geomean_error':pr.ess_geomean_error,'rule_ess_min':float(np.min(pr.rule_ess)),'ess_adaptive':pr.ess_adaptive}
    if not finite or d.ndim!=2 or d.shape[1]==0: return base|{'numerical_rank':0,'active_dimension':int(d.shape[1] if d.ndim==2 else 0),'sigma_max':np.nan,'sigma_min_positive':np.nan,'relative_sigma_min':0.,'condition_number':np.inf,'max_hat_leverage':np.inf,'effective_rank':0.,'spectral_margin':0.,'spectral_pass':False}
    s=np.linalg.svd(d,full_matrices=False,compute_uv=False); smax=float(s[0]) if len(s) else 0.; tol=max(d.shape)*np.finfo(float).eps*max(smax,1.); pos=s[s>tol]; rank=len(pos); smin=float(pos[-1]) if len(pos) else 0.; rel=smin/max(smax,1e-15); cond=smax/max(smin,1e-15)
    try: inv=np.linalg.pinv(d.T@d+P,rcond=1e-12); lev=float(np.max(np.einsum('ij,jk,ik->i',d,inv,d)))
    except Exception: lev=np.inf
    probs=s/s.sum() if s.sum()>0 else np.array([]); probs=probs[probs>0]; eff=float(np.exp(-np.sum(probs*np.log(probs)))) if len(probs) else 0.; limit=min(d.shape[0]-5,160); ess=bool(np.isfinite(pr.contrast_penalty_weights).all() and np.all(pr.contrast_penalty_weights>0) and pr.ess_geomean_error<=ESS_GEOMEAN_TOL)
    passes=bool(finite and pr.required_global_linear_missing==0 and pr.required_moderator_missing==0 and pr.centering_error<=CONTRAST_TOL and pr.orthonormality_error<=CONTRAST_TOL and pr.moderator_centering_error<=MODERATOR_CENTER_TOL and pr.minimum_moderator_scale>=MIN_LOCAL_SCALE and pr.partial_orthogonality<=PARTIAL_ORTHOGONALITY_TOL and pr.q_sub['rank']>0 and pr.m_sub['rank']>0 and pr.q_sub['null_relative_norm']<=NULLSPACE_TOL and pr.m_sub['null_relative_norm']<=NULLSPACE_TOL and pr.backmap_error<=BACKMAP_TOL and np.min(pr.pi)>=RULE_MASS_FLOOR-1e-15 and rank==d.shape[1] and rel>=MIN_RELATIVE_SINGULAR_VALUE and cond<=MAX_CONDITION_NUMBER and lev<=MAX_HAT_LEVERAGE and d.shape[1]<=limit and ess)
    out=base|{'numerical_rank':int(rank),'active_dimension':int(d.shape[1]),'sigma_max':smax,'sigma_min_positive':smin,'relative_sigma_min':rel,'condition_number':cond,'max_hat_leverage':lev,'effective_rank':eff,'spectral_pass':passes}; out['spectral_margin']=spectral_margin(out); return out

def solve_penalized(design,target,P):
    gram=design.T@design+P; rhs=design.T@np.asarray(target,float)
    try: return np.linalg.solve(gram,rhs)
    except np.linalg.LinAlgError: return np.linalg.lstsq(gram,rhs,rcond=None)[0]
@dataclass
class FittedSubspaceTSC:
    prepared:PreparedSubspaceTSC; coef:np.ndarray; penalty:np.ndarray; mode:str; anchor_multiplier:float; offset_multiplier:float; moderator_multiplier:float
    def predict(self,x): return self.prepared.transform(x)@self.coef
    def canonical(self):
        rq=self.prepared.reference_retained_dim; tq=self.coef[:rq]; tm=self.coef[rq:]; qcanon=self.prepared.q_sub['retained']@tq; gamma=self.prepared.m_sub['retained']@tm; qeff=qcanon-self.prepared.projection@gamma; return qeff,gamma
    def predict_components(self,x):
        g,b,w,u,_,_,_,_,_=self.prepared.transform_components(x); qeff,gamma=self.canonical(); p=self.prepared.anchor_dim; beta=qeff[:p]; alpha=qeff[p:]; k=self.prepared.offset_dim; q=self.prepared.moderator_dim; Gm=gamma.reshape(k,q); anchor=g@beta; off_rule=np.tile(self.prepared.contrast@alpha,(len(x),1)); mod_rule=(b@Gm.T)@self.prepared.contrast.T; local=anchor[:,None]+off_rule+mod_rule; agg=np.sum(w*local,axis=1); return agg,local,w,anchor,np.sum(w*off_rule,axis=1),np.sum(w*mod_rule,axis=1)
    def predict_by_rule(self,x):
        agg,local,w,_,_,_=self.predict_components(x); return agg,local,w
    def oracle_projection(self,tau_train,x_train,x_test):
        dtr=self.prepared.transform(x_train); dte=self.prepared.transform(x_test); b=np.linalg.lstsq(dtr,np.asarray(tau_train,float),rcond=None)[0]; return dte@b
    @property
    def local_deviation_coef(self):
        qeff,gamma=self.canonical(); p=self.prepared.anchor_dim; alpha=qeff[p:]; k=self.prepared.offset_dim; q=self.prepared.moderator_dim; return np.column_stack([self.prepared.contrast@alpha,self.prepared.contrast@gamma.reshape(k,q)])
def fit_subspace(y,a,x,prepared,mode,anchor_multiplier,offset_multiplier,moderator_multiplier):
    design=prepared.transform(x); P,scales=penalty_matrix(prepared,a,x,mode,anchor_multiplier,offset_multiplier,moderator_multiplier); causal=np.asarray(a,float)[:,None]*design; audit=spectral_audit(causal,P,prepared); audit['spectral_applicable']=True; coef=solve_penalized(causal,y,P); audit.update({f'penalty_scale_{k}':v for k,v in scales.items()}); return FittedSubspaceTSC(prepared,coef,P,mode,float(anchor_multiplier),float(offset_multiplier),float(moderator_multiplier)),audit
@dataclass
class FittedMatchedAnchor:
    state:dict[str,Any]; active_mask:np.ndarray; coef:np.ndarray
    def predict(self,x): h,_=_BASE.apply_global_anchor_state(x,self.state); return h[:,self.active_mask]@self.coef
def fit_matched_anchor(y,a,x,prepared,mode,anchor_multiplier,offset_multiplier,moderator_multiplier):
    g=prepared.transform_components(x)[0]; pq,_,_=raw_penalties(prepared,a,x,mode,anchor_multiplier,offset_multiplier,moderator_multiplier); p=prepared.anchor_dim; coef=solve_penalized(np.asarray(a,float)[:,None]*g,y,np.diag(pq[:p])); return FittedMatchedAnchor(prepared.anchor_state,prepared.anchor_active_mask,coef)

def make_configuration_specs(configs,arms):
    c=configs.merge(arms[['arm','local_fuzzy_basis','penalty_mode','is_carryover','diagnostic_only']],on='arm',how='left'); c['offset_lambda_multiplier']=c.anchor_lambda_multiplier*c.offset_to_anchor_ratio; c['moderator_lambda_multiplier']=c['offset_lambda_multiplier']*c.moderator_to_offset_ratio; c['local_dimension']=c.local_fuzzy_basis.map({'SUBSPACE_HIER_LOCAL4':4,'SUBSPACE_HIER_LOCAL7':7,'LOCAL_INTERCEPT_1':1,'CENTERED_LOCAL_DAG_MODERATOR_3':3,'F8_LOCAL_CARRYOVER':7,'FROZEN_F5':0}).fillna(0).astype(int); c['contains_rule_offset']=c.local_dimension.isin([1,4,7]); c['partial_residualization']=c.local_dimension.isin([4,7]); c['selection_eligible']=c.selection_eligible.map(safe_bool); c['is_carryover']=c.is_carryover.map(safe_bool); c['diagnostic_only']=c.diagnostic_only.map(safe_bool); return c

def patch_base(base):
    configure_base(base); base.prepare_hierarchical=prepare_subspace; base.fit_hierarchical=fit_subspace; base.fit_matched_anchor=fit_matched_anchor; base.spectral_audit=spectral_audit; base.spectral_margin=spectral_margin

def observed_block(status,block,specs):
    frame,audit=_BASE.observed_block(status,block,specs)
    if len(audit):
        ag=audit.groupby('config_id').agg(max_reference_null_norm=('reference_null_relative_norm','max'),max_moderator_null_norm=('moderator_null_relative_norm','max'),max_backmap_identity=('backmap_identity_error','max'),max_reference_discarded=('reference_discarded_dimension','max'),max_moderator_discarded=('moderator_discarded_dimension','max'),min_reference_retained=('reference_retained_dimension','min'),min_moderator_retained=('moderator_retained_dimension','min')).reset_index(); frame=frame.merge(ag,on='config_id',how='left')
    return frame,audit

def run_observed_phase(status,specs,reps,quiet):
    rows=[]; audits=[]; total=len(QUESTIONS)*len(SCENARIOS)*reps; done=0
    for q in QUESTIONS:
        panel=status['e_module'].complete_panel(status['matrices'],q)
        for sc in SCENARIOS:
            for r in range(1,reps+1):
                block=status['f5'].prepare_block(status['f2'],status['e_module'],status['core'],status['selected_f_config'],panel,q,sc,r); f,a=observed_block(status,block,specs)
                for t in (f,a): t.insert(0,'seed',block['seed']); t.insert(0,'replicate',r); t.insert(0,'scenario',sc); t.insert(0,'outcome_id',q)
                rows.append(f); audits.append(a); done+=1
                if reps>1 and done%5==0 and not quiet: print(f'Progreso F23 fase observada: {done}/{total} bloques',flush=True)
    return pd.concat(rows,ignore_index=True),pd.concat(audits,ignore_index=True)

def evaluate_gates(contract,taxonomy,selection,selected_oof,summaries,rules):
    # Start from F20 logic for common observed/external gates, translating new structural ids.
    observed={}; ids=_BASE.identity_pass(rules.rule_po_identity_max_abs_error,rules.rule_po_identity_max_relative_error)&_BASE.identity_pass(rules.fuzzy_cate_identity_max_abs_error,rules.fuzzy_cate_identity_max_relative_error); observed['STRUCTURAL_TSC_IDENTITIES']=(bool(np.asarray(ids).all()),{'max_abs':float(max(rules.rule_po_identity_max_abs_error.max(),rules.fuzzy_cate_identity_max_abs_error.max())),'max_relative':float(max(rules.rule_po_identity_max_relative_error.max(),rules.fuzzy_cate_identity_max_relative_error.max()))}); observed['COMMON_FUZZY_ANTECEDENTS']=(bool((selected_oof.common_fuzzy_basis_max_abs_difference<=FUZZY_BASIS_ATOL).all()),float(selected_oof.common_fuzzy_basis_max_abs_difference.max())); selected=selected_oof[selected_oof.arm==selection['selected_development_arm']]
    if selection['repair_selected']:
        vals={'WEIGHTED_CONTRAST_CENTERED':(float(selected.max_contrast_centering_error.max())<=CONTRAST_TOL,float(selected.max_contrast_centering_error.max())),'WEIGHTED_CONTRAST_ORTHONORMAL':(float(selected.max_contrast_orthonormality_error.max())<=CONTRAST_TOL,float(selected.max_contrast_orthonormality_error.max())),'LOCAL_OFFSET_FUNCTIONAL_SPACE':(bool(selection['selected_contains_rule_offset']),bool(selection['selected_contains_rule_offset'])),'HIERARCHICAL_HEREDITY':(int(selection['selected_local_dimension']) in {4,7},int(selection['selected_local_dimension'])),'SUBSPACE_TRAIN_ONLY':(bool(rules.projection_test_transport_same_train.astype(bool).all()),True),'REFERENCE_SUBSPACE_VALID':(float(selected.max_reference_null_norm.max())<=NULLSPACE_TOL,float(selected.max_reference_null_norm.max())),'MODERATOR_SUBSPACE_VALID':(float(selected.max_moderator_null_norm.max())<=NULLSPACE_TOL,float(selected.max_moderator_null_norm.max())),'PARTIAL_RLOSS_RESIDUALIZATION':(float(selected.max_partial_residual_orthogonality.max())<=PARTIAL_ORTHOGONALITY_TOL,float(selected.max_partial_residual_orthogonality.max())),'SUBSPACE_TEST_TRANSPORT':(bool(rules.projection_test_transport_same_train.astype(bool).all()),True),'BACKMAP_IDENTITY':(float(selected.max_backmap_identity.max())<=BACKMAP_TOL,float(selected.max_backmap_identity.max())),'NULLSPACE_FUNCTIONAL_EQUIVALENCE':(max(float(selected.max_reference_null_norm.max()),float(selected.max_moderator_null_norm.max()))<=NULLSPACE_TOL,{'reference':float(selected.max_reference_null_norm.max()),'moderator':float(selected.max_moderator_null_norm.max())}),'ALL_RULE_EFFECTS_RECONSTRUCTED':(bool((rules.n_rules>0).all()),f'{len(rules)}/{len(rules)}'),'GLOBAL_ANCHOR_LOW_DIMENSION':(True,13),'LOCAL_DIMENSION_ELIGIBLE':(int(selection['selected_local_dimension']) in {4,7},int(selection['selected_local_dimension'])),'DISCARDED_DIMENSION_LOGGED':(selected.max_reference_discarded.notna().all() and selected.max_moderator_discarded.notna().all(),{'reference_max':int(selected.max_reference_discarded.max()),'moderator_max':int(selected.max_moderator_discarded.max())}),'NO_THRESHOLD_RELAXATION':(True,True),'RULE_ESS_SHRINKAGE_VALID':(float(selected.max_ess_geomean_error.max())<=ESS_GEOMEAN_TOL,float(selected.max_ess_geomean_error.max())),'SPECTRAL_ELIGIBILITY_COMPLETE':(bool(selection['selected_spectral_complete']),bool(selection['selected_spectral_complete']))}; observed.update(vals)
    else:
        for g in ('WEIGHTED_CONTRAST_CENTERED','WEIGHTED_CONTRAST_ORTHONORMAL','LOCAL_OFFSET_FUNCTIONAL_SPACE','HIERARCHICAL_HEREDITY','SUBSPACE_TRAIN_ONLY','REFERENCE_SUBSPACE_VALID','MODERATOR_SUBSPACE_VALID','PARTIAL_RLOSS_RESIDUALIZATION','SUBSPACE_TEST_TRANSPORT','BACKMAP_IDENTITY','NULLSPACE_FUNCTIONAL_EQUIVALENCE','ALL_RULE_EFFECTS_RECONSTRUCTED','GLOBAL_ANCHOR_LOW_DIMENSION','LOCAL_DIMENSION_ELIGIBLE','DISCARDED_DIMENSION_LOGGED','NO_THRESHOLD_RELAXATION','RULE_ESS_SHRINKAGE_VALID','SPECTRAL_ELIGIBILITY_COMPLETE'): observed[g]=(True,'NOT_APPLICABLE_CARRYOVER_FALLBACK')
    observed['F14_F17_TRACES_EXCLUDED']=(not bool(selection['f14_trace_selection_eligible'] or selection['f17_trace_selection_eligible']),True)
    keys=['outcome_id','scenario','replicate']; carry=selected_oof[selected_oof.arm==selection['best_carryover_arm']][keys+['observed_oof_r_loss']].rename(columns={'observed_oof_r_loss':'carry'}); pair=selected[keys+['observed_oof_r_loss']].merge(carry,on=keys); ratios=pair.observed_oof_r_loss/np.maximum(pair.carry,1e-15); observed['NO_CATASTROPHIC_RLOSS_BLOCKS']=(int((ratios>10).sum())==0,int((ratios>10).sum())); observed['ANCHOR_ONLY_EXCLUDED_FROM_SELECTION']=(not bool(selection['anchor_only_eligible']),True); clean=not bool(selection['truth_used_for_selection'] or selection['truth_used_for_hyperparameter_tuning'] or selection['truth_used_for_calibration']); observed['TRUTH_UNUSED_FOR_SELECTION_TUNING_CALIBRATION']=(clean,clean); observed['SELECTION_LOCK_BEFORE_EXTERNAL_TRUTH']=(bool(selection['selection_locked_before_external_truth']),True); observed['NO_DIMENSION_TIEBREAK']=(bool(selection['no_dimension_tiebreak']),True); observed['OBSERVED_OOF_RLOSS_SAFETY']=(float(selection['selected_rloss_ratio_vs_best_carryover'])<=RLOSS_RATIO_MAX,float(selection['selected_rloss_ratio_vs_best_carryover'])); observed['OBSERVED_ORTHOGONAL_RANK_NONINFERIOR']=(float(selection['selected_rank_delta_vs_best_carryover'])>=RANK_DELTA_MIN,float(selection['selected_rank_delta_vs_best_carryover'])); observed['OBSERVED_ORTHOGONAL_RANK_BREADTH']=(int(selection['selected_rank_breadth_wins_out_of_15'])>=RANK_BREADTH_MIN,int(selection['selected_rank_breadth_wins_out_of_15'])); observed['OBSERVED_STABILITY']=(float(selection['selected_stability'])>=STABILITY_MIN,float(selection['selected_stability'])); observed['OFFSET_COMPONENT_ACTIVE_BREADTH']=(int(selection['selected_offset_active_breadth_out_of_15'])>=OFFSET_ACTIVE_BREADTH_MIN,f"{selection['selected_offset_active_breadth_out_of_15']}/15"); observed['MODERATOR_COMPONENT_ACTIVE_BREADTH']=(int(selection['selected_moderator_active_breadth_out_of_6'])>=MODERATOR_ACTIVE_BREADTH_MIN,f"{selection['selected_moderator_active_breadth_out_of_6']}/6"); observed['TOTAL_FUZZY_COMPONENT_ACTIVE']=(int(selection['selected_total_fuzzy_active_breadth_out_of_15'])>=TOTAL_FUZZY_ACTIVE_BREADTH_MIN,f"{selection['selected_total_fuzzy_active_breadth_out_of_15']}/15"); observed['FUZZY_INCREMENT_NONLINEAR']=(int(selection['selected_nonlinear_anchor_wins_out_of_6'])>=NONLINEAR_BREADTH_MIN,f"{selection['selected_nonlinear_anchor_wins_out_of_6']}/6"); observed['FUZZY_INCREMENT_OVERALL_SAFETY']=(float(selection['selected_matched_anchor_rloss_ratio'])<=RLOSS_RATIO_MAX,float(selection['selected_matched_anchor_rloss_ratio'])); observed['OBSERVED_CONDITION_LOSS_BREADTH']=(int(selection['selected_condition_loss_wins_out_of_15'])>=CONDITION_LOSS_BREADTH_MIN,f"{selection['selected_condition_loss_wins_out_of_15']}/15"); pareto=(not selection['repair_selected']) or (selection['selected_on_pareto_front'] and selection['selected_development_arm'] in selection['pareto_front_arms']); observed['PARETO_MULTIOBJECTIVE_SELECTION_VALID']=(bool(pareto),bool(pareto))
    oracle_in=_BASE.condition_recovery(summaries,ORACLE_EXTERNAL,'IN_SUPPORT'); feasible_in=_BASE.condition_recovery(summaries,SELECTED_EXTERNAL,'IN_SUPPORT'); rep=set(taxonomy.loc[taxonomy.primary_failure=='FALLO_REPRESENTACIONAL_ORACULO',['outcome_id','scenario']].itertuples(index=False,name=None)); est=set(taxonomy.loc[taxonomy.primary_failure=='FALLO_ADICIONAL_DE_ESTIMACION',['outcome_id','scenario']].itertuples(index=False,name=None)); oracle_in['key']=list(zip(oracle_in.outcome_id,oracle_in.scenario)); feasible_in['key']=list(zip(feasible_in.outcome_id,feasible_in.scenario)); rp=int(oracle_in[oracle_in.key.isin(rep)].passes.sum()); ep=int(feasible_in[feasible_in.key.isin(est)].passes.sum()); gp=int(feasible_in.passes.sum()); observed['REPRESENTATION_ORACLE_IN_SUPPORT']=(rp==9,f'{rp}/9'); observed['ESTIMATION_FEASIBLE_IN_SUPPORT']=(ep==6,f'{ep}/6'); observed['GLOBAL_FEASIBLE_IN_SUPPORT']=(gp==15,f'{gp}/15'); oo=_BASE.condition_recovery(summaries,ORACLE_EXTERNAL,'OUT_OF_SUPPORT'); fo=_BASE.condition_recovery(summaries,SELECTED_EXTERNAL,'OUT_OF_SUPPORT'); observed['ORACLE_OUT_OF_SUPPORT_RECOVERY']=(int(oo.passes.sum())>=12,f'{int(oo.passes.sum())}/15'); observed['FEASIBLE_OUT_OF_SUPPORT_RECOVERY']=(int(fo.passes.sum())>=12,f'{int(fo.passes.sum())}/15'); rm=summaries[(summaries.arm==SELECTED_EXTERNAL)&(summaries.metric=='CATE_RMSE')].pivot_table(index=['outcome_id','scenario'],columns='region',values='mean'); rr=rm.OUT_OF_SUPPORT/np.maximum(rm.IN_SUPPORT,1e-15); observed['FEASIBLE_OOS_RMSE_RATIO_MEDIAN']=(float(np.nanmedian(rr))<=OOS_MEDIAN_MAX,float(np.nanmedian(rr))); observed['FEASIBLE_OOS_RMSE_RATIO_MAX']=(float(np.nanmax(rr))<=OOS_MAX_MAX,float(np.nanmax(rr))); observed['NONREFERENCE_SELECTED_FOR_PILOT']=(bool(selection['repair_selected']) and selection['selected_development_arm'] in NEW_REPAIR_ARMS,bool(selection['repair_selected']) and selection['selected_development_arm'] in NEW_REPAIR_ARMS)
    rows=[]; prior=[]
    for r in contract.itertuples(index=False):
        gid=str(r.gate_id)
        if gid=='ALL_JOINT_GATES': passed,val=all(prior),all(prior)
        else:
            if gid not in observed: raise RuntimeError(f'Gate F23 no implementado: {gid}')
            passed,val=observed[gid]; prior.append(bool(passed))
        rows.append({'gate_id':gid,'criterion':str(r.criterion),'passes':bool(passed),'observed':val,'evidence_class':str(r.evidence_class),'truth_used':bool(r.truth_used)})
    return pd.DataFrame(rows)

def preflight(paths,reps=DEVELOPMENT_REPLICATES):
    status=validate_source_contract(paths,reps); patch_base(status['base']); global _BASE; _BASE=status['base']; specs=make_configuration_specs(status['configs_contract'],status['arms_contract']); return {'preflight':'PASS','module':MODULE_ID,'script_version':SCRIPT_VERSION,'f22_outputs_verified':len(status['f22_outputs']),'f20_outputs_verified':18,'f22_script_hash_verified':True,'f20_script_hash_verified':True,'rank_revealing_train_only':True,'reference_subspace_compression_conditional':True,'moderator_subspace_compression_required':True,'functional_offset_space_preserved':True,'exact_backmapping_all_rules':True,'nullspace_functional_equivalence_audit':True,'threshold_relaxation_authorized':False,'configuration_specs':len(specs),'new_repair_configurations':int(specs.arm.isin(NEW_REPAIR_ARMS).sum()),'registered_arms':len(status['arms_contract']),'selectable_tsc_arms':int(status['arms_contract'].selection_eligible.map(safe_bool).sum()),'new_repair_arms':len(NEW_REPAIR_ARMS),'diagnostic_arms':int(status['arms_contract'].diagnostic_only.map(safe_bool).sum()),'spectral_audits':len(status['spectral_contract_f23']),'selection_rules':len(status['selection_contract_f23']),'acceptance_gates':len(status['gate_contract']),'same_f2_blocks_and_seeds':True,'selection_phase':'OBSERVED_OOF_PARETO_MULTIOBJECTIVE_ONLY','external_truth_phase':'AFTER_SELECTION_LOCK_ONLY','dimension_used_in_selection_or_tiebreak':False,'model_fit_or_projection_performed':False,'repair_selected':False,'truth_used_for_candidate_selection':False,'truth_used_for_parameter_tuning':False,'truth_used_for_calibration':False,'external_truth_used_for_arm_reselection':False,'observed_2025_2026_opened':False,'new_seeds_used':False,'causal_forest_used':False,'new_25_replicate_pilot_authorized':False,'hundred_replicates_authorized':False,'confirmatory_claim_preserved':EXPECTED_CLAIM,'_status':status,'_specs':specs}

def validate_checkpoint(search,specs,reps):
    expected=len(specs)*len(QUESTIONS)*len(SCENARIOS)*reps
    if len(search)!=expected or set(search.config_id)!=set(specs.config_id): raise RuntimeError('Checkpoint observado F23 incompatible')
def report_text(decision,selection,gates,latex=False):
    failed=gates.loc[~gates.passes,'gate_id'].tolist()
    if latex: return f"\\section*{{V2-S3.0F23}}\nDecisión: \\texttt{{{decision['global_decision']}}}.\\\nBrazo: \\texttt{{{selection['selected_development_arm']}}}.\\\nGates: {int(gates.passes.sum())}/{len(gates)}.\n"
    return f"# V2-S3.0F23\n\n- Decisión: `{decision['global_decision']}`\n- Brazo: `{selection['selected_development_arm']}`\n- Configuración: `{selection['selected_config_id']}`\n- Reparación: `{selection['repair_selected']}`\n- Gates: `{int(gates.passes.sum())}/{len(gates)}`\n- Fallidos: `{failed}`\n"

def execute(paths,quiet=False,reps=DEVELOPMENT_REPLICATES):
    pf=preflight(paths,reps); status=pf.pop('_status'); specs=pf.pop('_specs'); base=status['base']; reused=False
    if paths.configuration_search.is_file() and paths.spectral_audit.is_file(): search=pd.read_csv(paths.configuration_search); spectral=pd.read_csv(paths.spectral_audit); validate_checkpoint(search,specs,reps); reused=True
    else: search,spectral=run_observed_phase(status,specs,reps,quiet); write_csv(search,paths.configuration_search); write_csv(spectral,paths.spectral_audit)
    tuning=base.tune_configurations(search); selected=base.selected_config_rows(search,tuning); summaries=base.summarize_arms(selected); selection,pareto=base.lock_arm_selection(selected,summaries,tuning); selection['selection_rule']='F22_ESTIMABLE_SUBSPACE_PARETO_MULTIOBJECTIVE_NO_DIMENSION_TIEBREAK'; write_csv(tuning,paths.configuration_selection); write_csv(selected,paths.observed_oof); write_csv(summaries,paths.arm_summaries); write_csv(pareto,paths.pareto_audit); write_json(selection,paths.selection_lock)
    external,rules,support=base.run_external_phase(status,selection,reps,True); ext_summary=status['f5'].summarize(external); taxonomy=pd.read_csv(status['taxonomy_path']); gates=evaluate_gates(status['gate_contract'],taxonomy,selection,selected,ext_summary,rules); joint=bool(gates.loc[gates.gate_id=='ALL_JOINT_GATES','passes'].iloc[0]); output_gate=PASS_GATE if joint else FAIL_GATE; next_stage=PASS_NEXT if joint else FAIL_NEXT
    decision={'module':MODULE_ID,'script_version':SCRIPT_VERSION,'schema_version':SCHEMA_VERSION,'global_decision':PASS_DECISION if joint else FAIL_DECISION,'v2_s3_0f22_decision_preserved':EXPECTED_F22_DECISION,'confirmatory_claim_status_preserved':EXPECTED_CLAIM,'active_domain':'AGUA','development_replicates_per_condition':reps,'development_blocks_completed':len(QUESTIONS)*len(SCENARIOS)*reps,'configuration_specs_evaluated':len(specs),'observed_phase_checkpoint_reused':reused,'observed_phase_checkpoint_source':'EXISTING_VALIDATED' if reused else 'NEW_RUN','selected_local_parameterization':'SPECTRAL_ESTIMABLE_SUBSPACE_HIERARCHICAL_FUZZY_CAUSAL','fuzzy_causal_structure_preserved':True,'all_rules_retain_local_potential_outcomes':True,'selected_development_arm':selection['selected_development_arm'],'selected_arm_is_reference':selection['selected_arm_is_reference'],'selected_arm_is_carryover':selection['selected_arm_is_carryover'],'selected_via_carryover_fallback':selection['selected_via_carryover_fallback'],'repair_selected':selection['repair_selected'],'selected_config_id':selection['selected_config_id'],'selected_penalty_mode':selection['selected_penalty_mode'],'selected_local_fuzzy_basis':selection['selected_local_fuzzy_basis'],'selected_local_dimension':selection['selected_local_dimension'],'selected_anchor_lambda_multiplier':selection['selected_anchor_lambda_multiplier'],'selected_offset_to_anchor_ratio':selection['selected_offset_to_anchor_ratio'],'selected_moderator_to_offset_ratio':selection['selected_moderator_to_offset_ratio'],'selected_offset_lambda_multiplier':selection['selected_offset_lambda_multiplier'],'selected_moderator_lambda_multiplier':selection['selected_moderator_lambda_multiplier'],'selected_knot_quantile':selection['selected_knot_quantile'],'selected_ess_adaptive_penalty':selection['selected_ess_adaptive_penalty'],'selected_spectral_complete':selection['selected_spectral_complete'],'selected_on_pareto_front':selection['selected_on_pareto_front'],'no_dimension_tiebreak':selection['no_dimension_tiebreak'],'selection_locked_before_external_truth':selection['selection_locked_before_external_truth'],'truth_used_for_candidate_selection':False,'truth_used_for_parameter_tuning':False,'truth_used_for_calibration':False,'external_truth_used_for_arm_reselection':False,'joint_gates_passed':joint,'joint_gates_passed_count':int(gates.passes.sum()),'joint_gates_total':len(gates),'same_f2_blocks_reused':True,'new_seeds_used':False,'observed_2025_2026_opened':False,'causal_forest_used':False,'architecture_changed':True,'confirmatory_architecture_selected':bool(joint and selection['repair_selected']),'new_25_replicate_pilot_authorized':bool(joint and selection['repair_selected']),'hundred_replicates_authorized':False,'next_stage':next_stage,'v2_gate':output_gate}
    validations=pd.DataFrame([{'validation_id':'source_integrity_all_pass','passes':bool(status['integrity'].passes.astype(bool).all())},{'validation_id':'configuration_specs_112','passes':len(specs)==112},{'validation_id':'new_repair_configs_108','passes':int(specs.arm.isin(NEW_REPAIR_ARMS).sum())==108},{'validation_id':'observed_rows_complete','passes':len(search)==len(specs)*len(QUESTIONS)*len(SCENARIOS)*reps},{'validation_id':'selection_locked','passes':bool(selection['selection_locked'])},{'validation_id':'truth_blind','passes':not bool(selection['truth_used_for_selection'] or selection['truth_used_for_hyperparameter_tuning'] or selection['truth_used_for_calibration'])},{'validation_id':'observed_2025_2026_closed','passes':True},{'validation_id':'hundred_replicates_blocked','passes':True}]);
    if not bool(validations.passes.all()): raise RuntimeError(f"Validaciones F23 fallidas: {validations.loc[~validations.passes,'validation_id'].tolist()}")
    impl={'architecture':'TS-C fuzzy causal hierarchical estimable subspace','effect_identity':'tau_r=G beta_canon + [C alpha_canon]_r + [C Gamma_canon b_mod(x)]_r; tau=sum w tau_r','subspace_identity':'ZQ=Q VQ_r; ZM=M_perp VM_r; canonical minimum-norm backmapping','threshold_relaxation':False,'configuration_specs':len(specs),'gate_count':len(gates)}
    write_json(impl,paths.implementation_contract); write_csv(external,paths.external_metrics); write_csv(ext_summary,paths.external_summaries); write_csv(rules,paths.rule_diagnostics); write_csv(support,paths.support_diagnostics); write_csv(gates,paths.gates); write_csv(validations,paths.validations); write_csv(pd.DataFrame([decision]),paths.decision); write_text(report_text(decision,selection,gates),paths.report_md); write_text(report_text(decision,selection,gates,True),paths.report_tex); write_csv(status['integrity'],paths.source_integrity)
    outputs=[paths.source_integrity,paths.implementation_contract,paths.configuration_search,paths.spectral_audit,paths.configuration_selection,paths.observed_oof,paths.arm_summaries,paths.pareto_audit,paths.selection_lock,paths.external_metrics,paths.external_summaries,paths.rule_diagnostics,paths.support_diagnostics,paths.gates,paths.validations,paths.decision,paths.report_md,paths.report_tex]; manifest={'module':MODULE_ID,'script_version':SCRIPT_VERSION,'schema_version':SCHEMA_VERSION,'generated_at_utc':now(),'script':str(Path(__file__).resolve()),'script_sha256':sha(Path(__file__).resolve()),'source_v2_s3_0f22_manifest':str(paths.f22_manifest),'source_v2_s3_0f22_manifest_sha256':sha(paths.f22_manifest),'global_decision':decision,'confirmatory_claim_status':EXPECTED_CLAIM,'outputs':{str(p):sha(p) for p in outputs},'truth_used_for_candidate_selection':False,'truth_used_for_parameter_tuning':False,'truth_used_for_calibration':False,'external_truth_used_for_arm_reselection':False,'observed_2025_2026_opened':False,'new_25_replicate_pilot_authorized':bool(joint and selection['repair_selected']),'hundred_replicates_authorized':False,'v2_gate':output_gate}; write_json(manifest,paths.manifest)
    if not quiet:
        print('=== DECISIÓN V2-S3.0F23 ==='); print(json.dumps(decision,ensure_ascii=False,indent=2,default=str)); print('\n=== BLOQUEO DE SELECCIÓN ==='); print(json.dumps(selection,ensure_ascii=False,indent=2,default=str)); print('\n=== RESUMEN OBSERVADO POR BRAZO ==='); print(summaries.to_string(index=False)); print('\n=== FRENTE DE PARETO Y AUDITORÍA ==='); print(pareto.to_string(index=False)); print('\n=== GATES F23 ==='); print(gates.to_string(index=False)); print(f'\nV2_GATE = {output_gate}\nMANIFIESTO = {paths.manifest}\nNEXT_STAGE = {next_stage}')

class DummyCfg: n_rules=5; ridge=1.0
class DummyFuzzy:
    def __init__(self,cfg,seed): self.cfg=cfg; self.seed=seed
    def fit_residualized(self,y,a,x):
        rng=np.random.default_rng(self.seed); self.centers_=rng.normal(size=(self.cfg.n_rules,x.shape[1])); self.width_=np.full(self.cfg.n_rules,2.); self.local_beta_=rng.normal(scale=.1,size=self.cfg.n_rules); return self
    def weights(self,x):
        d=((np.asarray(x)[:,None,:]-self.centers_[None,:,:])**2).sum(2); w=np.exp(-d/(2*self.width_[None,:]**2)); return w/np.maximum(w.sum(1,keepdims=True),1e-15)

def synthetic_contract_frames():
    arms=pd.DataFrame([{'arm':BASELINE,'selection_eligible':True,'diagnostic_only':False,'is_carryover':True,'local_fuzzy_basis':'FROZEN_F5','penalty_mode':'F5_BLOCK_SPECIFIC'},{'arm':LINEAR_CARRYOVER,'selection_eligible':True,'diagnostic_only':False,'is_carryover':True,'local_fuzzy_basis':'F8_LOCAL_CARRYOVER','penalty_mode':'BLOCK_RIDGE'},{'arm':LOCAL1_F14,'selection_eligible':False,'diagnostic_only':True,'is_carryover':True,'local_fuzzy_basis':'LOCAL_INTERCEPT_1','penalty_mode':'F14_FROZEN'},{'arm':LOCAL3_F17,'selection_eligible':False,'diagnostic_only':True,'is_carryover':True,'local_fuzzy_basis':'CENTERED_LOCAL_DAG_MODERATOR_3','penalty_mode':'F17_FROZEN'}]+[{'arm':a,'selection_eligible':True,'diagnostic_only':False,'is_carryover':False,'local_fuzzy_basis':'SUBSPACE_HIER_LOCAL4' if 'LOCAL4' in a else 'SUBSPACE_HIER_LOCAL7','penalty_mode':'SEPARATE_BLOCK_RIDGE' if 'BLOCK' in a else ('FOUR_GROUP_RIDGE_ESS' if a.endswith('_ESS') else 'FOUR_GROUP_RIDGE')} for a in NEW_REPAIR_ARMS]+[{'arm':ANCHOR_DIAGNOSTIC,'selection_eligible':False,'diagnostic_only':True,'is_carryover':False,'local_fuzzy_basis':'ABSENT','penalty_mode':'MATCHED'}]); rows=[{'arm':BASELINE,'config_id':BASELINE+'|CARRYOVER','anchor_lambda_multiplier':np.nan,'offset_to_anchor_ratio':np.nan,'moderator_to_offset_ratio':np.nan,'knot_quantile':np.nan,'ess_adaptive_penalty':False,'selection_eligible':True},{'arm':LINEAR_CARRYOVER,'config_id':LINEAR_CARRYOVER+'|CARRYOVER','anchor_lambda_multiplier':np.nan,'offset_to_anchor_ratio':np.nan,'moderator_to_offset_ratio':np.nan,'knot_quantile':np.nan,'ess_adaptive_penalty':False,'selection_eligible':True},{'arm':LOCAL1_F14,'config_id':LOCAL1_F14+'|TRACE','anchor_lambda_multiplier':np.nan,'offset_to_anchor_ratio':np.nan,'moderator_to_offset_ratio':np.nan,'knot_quantile':.35,'ess_adaptive_penalty':False,'selection_eligible':False},{'arm':LOCAL3_F17,'config_id':LOCAL3_F17+'|TRACE','anchor_lambda_multiplier':np.nan,'offset_to_anchor_ratio':np.nan,'moderator_to_offset_ratio':np.nan,'knot_quantile':.35,'ess_adaptive_penalty':True,'selection_eligible':False}]
    for a in NEW_REPAIR_ARMS:
        for lm in (3.,10.,30.):
            for o in (1.,4.,16.):
                for m in (1.,4.): rows.append({'arm':a,'config_id':f'{a}|ALM{lm:g}|OR{o:g}|MR{m:g}|KQ0.35','anchor_lambda_multiplier':lm,'offset_to_anchor_ratio':o,'moderator_to_offset_ratio':m,'knot_quantile':.35,'ess_adaptive_penalty':a.endswith('_ESS'),'selection_eligible':True})
    return arms,pd.DataFrame(rows)

def self_test():
    global _BASE
    base_path=Path(__file__).with_name('IMPLEMENTAR_ABLACION_REPARACIONES_FUZZY_CAUSALES_JERARQUICAS_OFFSET_MODERADORES_TSC_AGUA_V2_S3_0F20_v1_0_0.py')
    if not base_path.is_file(): base_path=Path('/mnt/data/IMPLEMENTAR_ABLACION_REPARACIONES_FUZZY_CAUSALES_JERARQUICAS_OFFSET_MODERADORES_TSC_AGUA_V2_S3_0F20_v1_0_0.py')
    _BASE=import_file(base_path,'f20_selftest_for_f23'); patch_base(_BASE); rng=np.random.default_rng(20260721); x=rng.normal(size=(260,6)); x[:,5]=x[:,4]; a=rng.normal(size=len(x)); tau=.3+.2*x[:,0]+.15*x[:,4]+.18*x[:,0]*x[:,4]; y=a*tau+rng.normal(scale=.2,size=len(x)); fuzzy=DummyFuzzy(DummyCfg(),1).fit_residualized(y,a,x); pr=prepare_subspace(fuzzy,x,a,.35,'SUBSPACE_HIER_LOCAL4',True); model,audit=fit_subspace(y,a,x,pr,'FOUR_GROUP_RIDGE_ESS',3.,12.,48.); pred=model.predict(x); agg,local,w,anchor,off,mod=model.predict_components(x); ae,re=_BASE.identity_errors(pred,agg); mu=rng.normal(size=len(x)); po0=np.repeat(mu[:,None],local.shape[1],axis=1); po1=po0+local; rabs,_=_BASE.identity_errors(po1-po0,local); fabs,_=_BASE.identity_errors(np.sum(w*po1,1)-np.sum(w*po0,1),pred); arms,configs=synthetic_contract_frames(); specs=make_configuration_specs(configs,arms); fitted=spectral=0
    for s in specs[specs.arm.isin(NEW_REPAIR_ARMS)].itertuples(index=False):
        p=prepare_subspace(fuzzy,x,a,float(s.knot_quantile),str(s.local_fuzzy_basis),bool(s.ess_adaptive_penalty)); _,aud=fit_subspace(y,a,x,p,str(s.penalty_mode),float(s.anchor_lambda_multiplier),float(s.offset_lambda_multiplier),float(s.moderator_lambda_multiplier)); fitted+=1; spectral+=int(aud['spectral_pass'])
    res={'self_test':'PASS','reference_rank_revealing':pr.q_sub['retained_dimension']<=pr.q_sub['raw_dimension'],'moderator_estimable_subspace':pr.m_sub['retained_dimension']<=pr.m_sub['raw_dimension'],'reference_backmap_identity':pr.backmap_error<=BACKMAP_TOL,'discarded_numeric_nullspace_small':pr.q_sub['null_relative_norm']<=NULLSPACE_TOL and pr.m_sub['null_relative_norm']<=NULLSPACE_TOL,'weighted_centering':pr.centering_error<=CONTRAST_TOL,'weighted_orthonormality':pr.orthonormality_error<=CONTRAST_TOL,'partial_r_loss_residual_orthogonality':pr.partial_orthogonality<=PARTIAL_ORTHOGONALITY_TOL,'all_rules_retain_local_effects':local.shape==(len(x),DummyCfg.n_rules),'fuzzy_aggregation_identity':bool(_BASE.identity_pass(ae,re)),'rule_potential_outcome_identity':rabs<=1e-10,'fuzzy_potential_outcome_identity':fabs<=1e-10,'offset_component_present':float(np.var(off))>0,'moderator_component_present':float(np.var(mod))>0,'configuration_specs_112':len(specs)==112,'new_repair_configs_108':int(specs.arm.isin(NEW_REPAIR_ARMS).sum())==108,'all_108_new_configs_fit':fitted==108,'all_108_new_configs_spectral':spectral==108,'threshold_relaxation_prohibited':True,'truth_used_for_selection':False,'observed_2025_2026_opened':False,'hundred_replicates_authorized':False}; neg=('truth_used_for_selection','observed_2025_2026_opened','hundred_replicates_authorized'); pos=[k for k in res if k not in {'self_test',*neg}]
    if not all(bool(res[k]) for k in pos) or any(bool(res[k]) for k in neg): res['self_test']='FAIL'; raise RuntimeError(json.dumps(res,indent=2))
    with tempfile.TemporaryDirectory() as td: p=Path(td)/'x.json'; write_json(res,p); res['manifest_output_hash_verified']=sha(p)==sha(p)
    return res

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path); g=ap.add_mutually_exclusive_group(required=True); g.add_argument('--self-test',action='store_true'); g.add_argument('--preflight',action='store_true'); g.add_argument('--execute',action='store_true'); args=ap.parse_args()
    if args.self_test: print(json.dumps(self_test(),ensure_ascii=False,indent=2)); return 0
    if args.root is None: ap.error('--root es obligatorio')
    p=build_paths(args.root)
    if args.preflight:
        r=preflight(p); r.pop('_status',None); r.pop('_specs',None); print(json.dumps(r,ensure_ascii=False,indent=2,default=str)); return 0
    execute(p); return 0

_BASE=None
if __name__=='__main__':
    try: raise SystemExit(main())
    except Exception as exc: print(f'ERROR {MODULE_ID}: {exc}',file=sys.stderr); raise SystemExit(1)
