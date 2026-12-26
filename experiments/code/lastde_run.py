"""Matched Lastde and Lastde++ using the released black-box settings.
See TrustMedia-zju/Lastde_Detector ead6939, fastMDE.py and detection_black_box.sh.
Each source is seeded separately so that re-running one panel gives the same draws.
"""
from score import *
RUNS={key:(key,128,4,360,1)for key in ['core','news','cleannews','dom24','origin','outside']}|{'dx22':('dx22',32,16,135,1),'qa21':('qa21',64,8,135,1),'longqa':('longqa',256,2,135,1)}
from torch.nn.functional import cosine_similarity
import sys
EXTRA={}
def statistic(logp,m,factor,tau,check=False):
    # logp: samples by positions
    n=logp.shape[1];bins=factor*n
    ent=[]
    for t in range(1,min(n-m,tau)+1):
        u=logp.unfold(1,t,1).mean(2).unfold(1,m,1)
        v=cosine_similarity(u[:,:-1],u[:,1:],dim=-1)
        if check:
            hist=torch.stack([torch.histc(q,bins=bins,min=-1,max=1)for q in v])
        else:
            valid=(v>=-1)&(v<=1)
            ix=((v+1)*bins/2).long().clamp_(0,bins-1)
            hist=v.new_zeros((len(v),bins)).scatter_add_(1,ix,valid.float())
        a=hist/hist.sum(1,keepdim=True)
        ent.append(-torch.nansum(a*a.log(),1)/np.log(bins))
    sd=torch.stack(ent).std(0)
    return logp.mean(1)/sd
