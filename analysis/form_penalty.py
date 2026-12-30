"""Form of the consequents and penalty on the rules (Supplementary Section S10, Table S11).

Usage: python form_penalty.py simulated CONDITION FIRST LAST   (the article used replicates 1 to 50 of each condition)
       python form_penalty.py nitrate
Models: hier, covariate-dependent consequents with the strong penalty (TS-C); const, constant consequents with the weak
penalty; anchor, shared basis without memberships; const_strong and hier_weak, the crossed combinations; spline_only and
poly_only, non-fuzzy references. cv_* is the five-fold R-loss used to choose between configurations.
"""
import sys, pathlib, numpy as np, pandas as pd
ARGS = sys.argv[1:]; sys.argv = ["mi_boot.py", "lib"]
HERE = pathlib.Path(__file__).resolve().parent
exec(open(HERE / "mi_boot.py").read()); exec(open(HERE / "bench_b2.py").read())
WEAK=0.1
def fz_(yy,aa,xx): return core.AguaFuzzyEffectModel(core.AguaTSCConfig(R0,K0,H0,RIDGE),seed+1000).fit_residualized(yy,aa,xx)
def fitk(yy,aa,xx,kind):
    fz=fz_(yy,aa,xx)
    if kind=="const": return lambda q: np.asarray(fz.predict_effect(q),float).reshape(-1)
    if kind in("spline_only","poly_only"):
        sel=fz.selected_features_; z=fz._features(xx)[:,sel]; mu,sd=z.mean(0),z.std(0)+1e-12; zs=lambda q:(fz._features(q)[:,sel]-mu)/sd
        if kind=="spline_only": t=SplineTransformer(n_knots=3,degree=2,include_bias=False).fit(zs(xx)); g=lambda q:t.transform(zs(q))
        else:
            from sklearn.preprocessing import PolynomialFeatures
            t=PolynomialFeatures(2,include_bias=False).fit(zs(xx)); g=lambda q:t.transform(zs(q))
        ph=lambda q:np.column_stack([np.ones(len(q)),g(q)]); X=aa[:,None]*ph(xx)
        c=np.linalg.solve(X.T@X+WEAK*np.eye(X.shape[1]),X.T@yy); return lambda q:ph(q)@c
    prep=f23.prepare_subspace(fz,xx,aa,KQ,LB,False)
    def bl(q):
        g,b,w,*_=prep.transform_components(q); g,b,w=(np.asarray(v,float) for v in (g,b,w))
        if kind=="anchor": return [g]
        if kind=="const_strong": return [np.ones((len(q),1)),w]
        return [g,w,(w[:,:,None]*b[:,None,:]).reshape(len(q),-1)]
    B=bl(xx); cols=[aa[:,None]*k for k in B]; X=np.column_stack(cols); n=len(yy); pen=[]
    m={"hier":(30,480,1920),"anchor":(30,),"const_strong":(0,480),"hier_weak":(30,None,1920)}[kind]
    for k,C in enumerate(cols):
        sc=max(float(np.sum(C**2)/(n*C.shape[1])),1e-12); p=np.full(C.shape[1],WEAK if m[k] is None else m[k]*sc)
        if k==0: p[0]=0.
        pen.append(p)
    c=np.linalg.lstsq(X.T@X+np.diag(np.concatenate(pen)),X.T@yy,rcond=None)[0]
    return lambda q:np.column_stack(bl(q))@c

if ARGS[0] == "simulated":
    KIN=["hier","const","anchor","const_strong","hier_weak","spline_only","poly_only"]
    cond=ARGS[1]; rows=[]
    for rep in range(int(ARGS[2]),int(ARGS[3])+1):
        rng=np.random.default_rng([20261216,COND.index(cond),rep]); A,V,target,EV,EA=generate(cond,rng); tr,ev=partition(cond,rng)
        nu=eng._f29_c10l_shared_nuisance_with_splits(y=V[tr],a=A[tr],x=x[tr],groups=grp_[tr],seed=seed+rep)
        yy,aa=np.asarray(nu["y_tilde"]),np.asarray(nu["a_tilde"]); xx=x[tr]; gg=grp_[tr]
        r={"condition":cond,"replicate":rep}
        for k in KIN:
            gh=fitk(yy,aa,xx,k)(x[ev]); r["rmse_"+k]=float(np.sqrt(np.mean((gh-target[ev])**2))); r["rho_"+k]=float(stats.spearmanr(gh,target[ev]).statistic)
        u=np.unique(gg); np.random.default_rng(rep).shuffle(u); f={s:i%5 for i,s in enumerate(u)}; fo=np.array([f[s] for s in gg])
        for k in ("hier","const","anchor"):
            o=np.empty(len(yy))
            for j in range(5): t=fo!=j; o[~t]=fitk(yy[t],aa[t],xx[t],k)(xx[~t])
            r["cv_"+k]=float(np.mean((yy-aa*o)**2))
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUTROOT / f"form_penalty_simulated_{cond}.csv",index=False)
else:
    KIN=["hier","const","anchor","const_strong","hier_weak","spline_only"]
    def res(Yv):
        nu=eng._f29_c10l_shared_nuisance_with_splits(y=np.log1p(Yv),a=a,x=x,groups=grp,seed=seed); return np.asarray(nu["y_tilde"]),np.asarray(nu["a_tilde"])
    rng=np.random.default_rng(20261215); sets=[(-1,Y)]+[(k,impute(Y,x,a,cen,U,rng)) for k in range(20)]
    rows=[]
    for k,Yk in sets:
        yy,aa=res(Yk); base=np.mean(yy**2)
        for p in range(20):
            u=np.unique(grp); np.random.default_rng(1000+p).shuffle(u); f={v:i%5 for i,v in enumerate(u)}; fo=np.array([f[v] for v in grp]); r={"imputation":k,"partition":p}
            o={n:np.empty(len(yy)) for n in KIN+["constant"]}
            for j in range(5):
                tr=fo!=j; o["constant"][~tr]=np.sum(aa[tr]*yy[tr])/np.sum(aa[tr]**2)
                for n in KIN: o[n][~tr]=fitk(yy[tr],aa[tr],x[tr],n)(x[~tr])
            for n,g in o.items(): r[n]=100*(np.mean((yy-aa*g)**2)/base-1)
            rows.append(r)
    pd.DataFrame(rows).to_csv(OUTROOT / "form_penalty_nitrate.csv",index=False)
