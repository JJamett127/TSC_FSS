#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Núcleo TS-C Auto AGUA v1.2.0: reparación para muestra pequeña."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Sequence
import hashlib
import numpy as np
import pandas as pd

IMPLEMENTATION_VERSION="1.2.0"
ALLOWED_MAX_YEAR=2024

def _matrix(value:Any,name:str)->np.ndarray:
    x=np.asarray(value,dtype=float)
    if x.ndim==1:x=x[:,None]
    if x.ndim!=2 or len(x)==0 or not np.isfinite(x).all():raise ValueError(f"{name} debe ser matriz finita no vacía")
    return x
def _vector(value:Any,name:str)->np.ndarray:
    x=np.asarray(value,dtype=float).reshape(-1)
    if len(x)==0 or not np.isfinite(x).all():raise ValueError(f"{name} debe ser vector finito no vacío")
    return x
def _years(value:Any,n:int)->np.ndarray:
    y=np.asarray(value,dtype=float).reshape(-1)
    if len(y)!=n or not np.isfinite(y).all() or not np.equal(y,np.floor(y)).all():raise ValueError("years inválido")
    y=y.astype(int)
    if y.max()>ALLOWED_MAX_YEAR:raise ValueError("Fuga temporal: años >2024 prohibidos")
    return y
def _seed(*parts:Any)->int:return int.from_bytes(hashlib.sha256("|".join(map(str,parts)).encode()).digest()[:8],"little")%(2**32-1)
def _folds(n:int,k:int,seed:int)->np.ndarray:
    k=max(2,min(int(k),max(2,n//40)));order=np.random.default_rng(seed).permutation(n);out=np.empty(n,int);out[order]=np.arange(n)%k;return out
def _expand(x:np.ndarray)->np.ndarray:
    return np.column_stack([x,x*x,*[x[:,j:j+1]*x[:,k:k+1] for j in range(x.shape[1]) for k in range(j+1,x.shape[1])]])
def _ridge(d:np.ndarray,t:np.ndarray,alpha:float,intercept:bool=False)->np.ndarray:
    p=np.full(d.shape[1],float(alpha));
    if intercept:p[0]=0.
    return np.linalg.solve(d.T@d+np.diag(p),d.T@t)
def _standardize_fit(z:np.ndarray):
    m=z.mean(0);s=z.std(0);s[s<1e-8]=1.;return (z-m)/s,m,s
def _nuisance_predict(x:np.ndarray,t:np.ndarray,xt:np.ndarray)->np.ndarray:
    z,m,s=_standardize_fit(_expand(x));zt=(_expand(xt)-m)/s;d=np.column_stack([np.ones(len(z)),z]);dt=np.column_stack([np.ones(len(zt)),zt]);return dt@_ridge(d,t,1.,True)
def crossfit_residuals(y:Any,a:Any,x:Any,years:Any,folds:int=5,seed:int=20260721):
    y=_vector(y,"y");a=_vector(a,"a");x=_matrix(x,"x");_years(years,len(y))
    if len(a)!=len(y) or len(x)!=len(y):raise ValueError("Longitudes incompatibles")
    ids=_folds(len(y),folds,seed);yt=np.empty(len(y));at=np.empty(len(y))
    for f in np.unique(ids):
        tr,te=ids!=f,ids==f;yt[te]=y[te]-_nuisance_predict(x[tr],y[tr],x[te]);at[te]=a[te]-_nuisance_predict(x[tr],a[tr],x[te])
    if np.mean(at*at)<1e-8:raise ValueError("Variación residual del tratamiento insuficiente")
    return yt,at

@dataclass(frozen=True)
class AguaTSCConfig:
    n_rules:int=8
    antecedent_features:int=3
    width_scale:float=1.
    ridge:float=.01
    def __post_init__(self):
        if self.n_rules<2:raise ValueError("TS-C Auto exige M>=2")
        if self.antecedent_features<1 or self.width_scale<=0 or self.ridge<=0:raise ValueError("Configuración inválida")

class AguaFuzzyEffectModel:
    def __init__(self,config:AguaTSCConfig,seed:int=20260721):self.config=config;self.seed=int(seed);self.fitted_=False
    def _features(self,x):return (_expand(x)-self.feature_mean_)/self.feature_scale_
    def _fit_centers(self,z):
        rng=np.random.default_rng(self.seed);chosen=[int(rng.integers(len(z)))];dist=np.sum((z-z[chosen[0]])**2,1)
        for _ in range(1,self.config.n_rules):
            total=float(dist.sum());idx=int(rng.choice(len(z),p=dist/total)) if total>1e-15 else int(rng.integers(len(z)));chosen.append(idx);dist=np.minimum(dist,np.sum((z-z[idx])**2,1))
        return z[chosen]
    def weights(self,x):
        if not self.fitted_:raise RuntimeError("Modelo no ajustado")
        x=_matrix(x,"x");z=self._features(x)[:,self.selected_features_];lm=-.5*np.sum(((z[:,None,:]-self.rule_centers_[None,:,:])/self.config.width_scale)**2,2);lm-=lm.max(1,keepdims=True);mu=np.exp(lm);return mu/np.maximum(mu.sum(1,keepdims=True),1e-15)
    def fit_residualized(self,y_tilde,a_tilde,x):
        y=_vector(y_tilde,"y_tilde");a=_vector(a_tilde,"a_tilde");x=_matrix(x,"x");expanded=_expand(x);z,self.feature_mean_,self.feature_scale_=_standardize_fit(expanded);proxy=a*y/max(float(np.mean(a*a)),1e-12);proxy-=proxy.mean();scores=np.abs(z.T@proxy)/len(z);k=min(self.config.antecedent_features,z.shape[1]);self.selected_features_=np.argsort(scores)[-k:];self.rule_centers_=self._fit_centers(z[:,self.selected_features_]);self.fitted_=True;w=self.weights(x);self.local_beta_=_ridge(a[:,None]*w,y,self.config.ridge);self.fit_r_loss_=float(np.mean((y-a*(w@self.local_beta_))**2));return self
    def predict_effect(self,x):return self.weights(x)@self.local_beta_
    def rule_audit(self,x):
        w=self.weights(x);return pd.DataFrame({"row_id":np.repeat(np.arange(len(w)),self.config.n_rules),"rule_id":np.tile(np.arange(self.config.n_rules),len(w)),"weight":w.reshape(-1),"local_treatment_effect":np.tile(self.local_beta_,len(w)),"weighted_effect":(w*self.local_beta_[None,:]).reshape(-1)})

class AguaTSCAutoOptimizer:
    def __init__(self,n_rules:Sequence[int]=(8,16),antecedent_features:Sequence[int]=(3,4),width_scales:Sequence[float]=(1.,1.5),ridges:Sequence[float]=(.001,.01,.1),inner_folds:int=3,seed:int=20260721,selection_policy:str="structural_loss",oof_calibration:bool=True):
        self.configurations=[AguaTSCConfig(int(m),int(k),float(w),float(r)) for m in n_rules for k in antecedent_features for w in width_scales for r in ridges];self.inner_folds=int(inner_folds);self.seed=int(seed);self.selection_policy=str(selection_policy);self.oof_calibration=bool(oof_calibration);self.fitted_=False
        if self.selection_policy not in {"legacy_high_ridge","structural_loss"}:raise ValueError("selection_policy inválida")
    def fit(self,y,a,x,years):
        y=_vector(y,"y");a=_vector(a,"a");x=_matrix(x,"x");years=_years(years,len(y));yt,at=crossfit_residuals(y,a,x,years,5,_seed(self.seed,"crossfit"));ids=_folds(len(y),self.inner_folds,_seed(self.seed,"inner"));rows=[]
        for cid,cfg in enumerate(self.configurations):
            losses=[];oof=np.empty(len(y))
            for f in np.unique(ids):
                tr,te=ids!=f,ids==f;m=AguaFuzzyEffectModel(cfg,_seed(self.seed,cid,f)).fit_residualized(yt[tr],at[tr],x[tr]);oof[te]=m.predict_effect(x[te]);losses.append(float(np.mean((yt[te]-at[te]*oof[te])**2)))
            z=at*oof;gamma=float(np.dot(z,yt)/(np.dot(z,z)+1e-12));gamma=float(np.clip(gamma,.25,4.));cal_loss=float(np.mean((yt-at*(gamma*oof))**2));rows.append({"config_id":cid,"n_rules":cfg.n_rules,"antecedent_features":cfg.antecedent_features,"width_scale":cfg.width_scale,"ridge":cfg.ridge,"mean_r_loss":float(np.mean(losses)),"se_r_loss":float(np.std(losses,ddof=1)/np.sqrt(len(losses))),"oof_calibration_factor":gamma,"calibrated_oof_r_loss":cal_loss})
        self.search_results_=pd.DataFrame(rows);best=self.search_results_.sort_values(["mean_r_loss","n_rules","antecedent_features"]).iloc[0];self.best_internal_r_loss_=float(best.mean_r_loss);self.one_se_threshold_=float(best.mean_r_loss+best.se_r_loss);eligible=self.search_results_[self.search_results_.mean_r_loss<=self.one_se_threshold_].copy()
        if self.selection_policy=="legacy_high_ridge":eligible=eligible.sort_values(["n_rules","antecedent_features","ridge","width_scale"],ascending=[True,True,False,True])
        else:eligible=eligible.sort_values(["n_rules","antecedent_features","calibrated_oof_r_loss","ridge","width_scale"],ascending=[True,True,True,True,True])
        chosen=eligible.iloc[0];self.selected_config_=AguaTSCConfig(int(chosen.n_rules),int(chosen.antecedent_features),float(chosen.width_scale),float(chosen.ridge));self.eligible_configurations_=len(eligible);self.selected_internal_r_loss_=float(chosen.mean_r_loss);self.calibration_factor_=float(chosen.oof_calibration_factor) if self.oof_calibration else 1.;self.model_=AguaFuzzyEffectModel(self.selected_config_,_seed(self.seed,"final")).fit_residualized(yt,at,x);self.fitted_=True;return self
    def predict_effect_raw(self,x):
        if not self.fitted_:raise RuntimeError("Optimizador no ajustado")
        return self.model_.predict_effect(x)
    def predict_effect(self,x):return self.calibration_factor_*self.predict_effect_raw(x)

def make_optimizer(**kwargs):return AguaTSCAutoOptimizer(**kwargs)
def make_model(**kwargs):
    seed=int(kwargs.pop("seed",20260721));return AguaFuzzyEffectModel(AguaTSCConfig(**kwargs),seed)
