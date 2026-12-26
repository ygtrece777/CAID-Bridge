"""Single-passage adaptive exponent for CAID-Bridge. No labels or corpus statistics."""
import numpy as np
from resolution import resolve

def exponent(starts,limit=2,scale=2.0):
    q=np.asarray(starts)
    if q.ndim!=2 or q.shape[1]<1 or np.any(q<0):raise ValueError('Expected nonempty vectors of scored character counts')
    m=(q<=limit).sum(1)
    return 1+scale/np.sqrt(1+m)

def score_adaptive(a,starts):
    """Return scores, per-token allocations and diagnostics. Exclude both context tokens."""
    x=np.asarray(starts,float)
    p=exponent(x)
    rho=x.mean(1)
    w=1/(1+rho**p)
    # Recover unscaled lexical contributions at a zero structural weight.
    _,parts,d=resolve(a,x,'Gate0')
    A=a['FamiliarVar'].astype(float);C=a['CPDVar'].astype(float)
    H=a['Qcross'].astype(float);loss=H-a['Familiar'].astype(float)
    def allocate(v):
        total=v.sum(1,keepdims=True)
        return np.log1p(v.mean(1,keepdims=True))*v/np.where(total==0,1,total)
    n=x.shape[1]
    u=sum(parts.values())+(C-A)/(2+C+A)/n
    v=(1-(A+C)/6)/n+.5*allocate(H)-allocate(loss)
    credits=(1-w[:,None])*u+w[:,None]*v
    U,V=u.sum(1),v.sum(1)
    score=U+w*(V-U)
    np.testing.assert_allclose(credits.sum(1),score,atol=1e-10,rtol=1e-11)
    return score,credits,dict(p=p,rho=rho,weight=w,U=U,V=V,count=(x<=2).sum(1))
