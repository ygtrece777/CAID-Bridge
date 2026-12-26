"""Tighten moment solutions on hard positions before releasing numeric summaries."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from score import *
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp
import sys
def refine(a,b,c,d,y):
    a,b,c,d=[log_softmax(z.detach().cpu().numpy().astype(float).ravel())for z in (a,b,c,d)]
    p=np.exp(c)
    f=np.stack([b,a-b,d-b])
    f-=(f@p)[:,None]
    def obj(u):
        z=u@f
        return logsumexp(z),f@np.exp(log_softmax(z))
    sol=minimize(obj,np.array([1.,1.,0.]),jac=True,method='BFGS',options={'gtol':1e-10,'maxiter':500})
    q=log_softmax(sol.x@f);v=np.exp(q);u=np.exp(a)
    kl=p@(c-q); fit=v@(q-a)
    def mom(p,v):
        mu=p@v
        return v[y]-mu,p@(v-mu)**2
    z,sv=mom(v,c-q);m,mv=mom(u,q-a)
    assert abs(sol.jac).max()<1e-6
    other={}
    for k,ref,stat in [('Familiar',u,q),('Direct',u,c),('NoShift',u,c-q),('LocalNull',v,q),('Reverse',p,c-q)]:
        other[k],other[k+'Var']=mom(ref,stat)
    for k,ref,stat in [('RankQ',u,q),('RankR',v,c-q),('RankI',u,c)]:
        other[k]=ref@((stat<stat[y]).astype(float)+.5*(stat==stat[y]))-.5
    other.update(cov=u@((q-u@q)*(c-q-u@(c-q))),Qlog=q[y],Qcross=-u@q)
    return dict(err=abs(sol.jac).max(),CAID=c[y]-q[y],Main=q[y]-a[y],KL=kl,fitKL=fit,
        jensen=p@(c-a)-kl-fit,zCAID=z,zCAIDVar=sv,zMain=m,zMainVar=mv,
        **{'theta'+str(j+1):r for j,r in enumerate(sol.x)},**other), a[y], c[y]
