"""Frozen resolution-aware CAID-Bridge. Only local numerical arrays enter scoring."""
import numpy as np
def resolve(a,starts,mode='Resolution'):
    f,h,r,z,c,A,L,V,C,delta=(np.asarray(a[k],dtype=np.float64) for k in
        'Familiar Qcross CAID zCAID CPD FamiliarVar LocalNullVar zCAIDVar CPDVar Diff'.split())
    assert f.shape==starts.shape and np.min(h)>0
    mean=lambda x:x.mean(1,keepdims=True)
    total=lambda x:x.sum(1,keepdims=True)
    rho=mean(starts.astype(float))
    gate=1/(1+rho*rho)
    alpha=2+np.tanh(delta)
    if mode.startswith('Fixed'):alpha=np.full_like(alpha,float(mode[5:]))
    if mode=='Reverse':alpha=2-np.tanh(delta)
    if mode=='OldAlpha':alpha=np.sqrt((1+A)/(1+V))
    if mode=='ShiftAlpha':alpha=np.roll(alpha,1,axis=1)
    if mode=='AverageAlpha':alpha=np.broadcast_to(mean(alpha),alpha.shape)
    if mode.startswith('Gate'):gate=np.full_like(gate,float(mode[4:]))
    if mode=='Uniform':gate=1/(1+rho)
    if mode=='Cubic':gate=1/(1+rho**3)
    if mode=='NoRouting':gate=0*gate
    if mode=='Structural':gate=0*gate+1
    w=np.sqrt(h/(1+C+V))
    b=z-r+2*(np.logaddexp(0,r)-np.log(2))
    budget=total(w*h)
    fit=f/np.sqrt(1+V) if mode!='NoDiscount' else f
    if mode=='NoFamiliar':fit=0*fit
    if mode=='NoResidual':b=0*b
    if mode=='NoContext':c=0*c
    shift=.5*np.log(total(A).clip(1e-12)/total(L).clip(1e-12))
    norm=3. if not mode.startswith('Scale') else float(mode[5:])
    structural=1-(A+C)/(2*norm)
    if mode=='ContextOnly':structural=1-C/norm
    if mode=='SpreadOnly':structural=1-A/norm
    lexical=w*(fit+c+alpha*b+h*shift)/budget
    parts=dict(familiarity=(1-gate)*w*fit/budget,context=(1-gate)*w*c/budget,
               preference=(1-gate)*w*alpha*b/budget,dispersion=(1-gate)*w*h*shift/budget,
               structure=gate*structural/f.shape[1])
    score=(1-gate)*total(lexical)+gate*mean(structural)
    np.testing.assert_allclose(score,total(sum(parts.values())),atol=1e-10)
    assert np.isfinite(score).all()
    return score.ravel(),parts,dict(rho=rho.ravel(),gate=gate.ravel(),alpha=alpha,lexical=total(lexical).ravel(),structural=mean(structural).ravel())
