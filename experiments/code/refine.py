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
@torch.inference_mode()
def go(args):
    net=None
    for tag in args.tags:
        archive=Path('private')/(tag+'.npz')
        z=dict(np.load(archive))
        ix=np.argwhere((z['err']>1e-4)|(abs(z['jensen'])>1e-4))
        print(tag,'refining',len(ix),flush=True)
        if not len(ix):continue
        if net is None:net=models(args.base,args.instruct)
        tok,B,I=net
        extra=tag in ['external','outerclean']
        clean=tag in ['clean','bigclean','longclean','oneclean','outerclean']
        path=Path('private')/('docs'+('-extra' if extra else '')+('-normalized' if clean else '')+'.jsonl')
        docs={d['id']:d['text'] for d in read(path)}
        L=int(z['t'][-1])+2
        k=1 if tag in ['oneclean','local1'] else 8
        t=torch.tensor(z['t'],device='cuda')
        for i,j in ix:
            start=i//12*12
            rows=[tok.encode(docs[r],add_special_tokens=False).ids[:L] for r in z['ids'][start:start+12]]
            x=torch.tensor([r+[0]*(L-len(r)) for r in rows],device='cuda')
            def get(m):
                pred=m.model(x,use_cache=False).last_hidden_state
                z=m.lm_head(pred[:,t-1])[i-start,j].clone()
                w=x.unfold(1,k,1)[:,t-k,:].reshape(-1,k)
                u=m(w,logits_to_keep=1,use_cache=False).logits[(i-start)*len(t)+j,0].clone()
                return z.float(),u.float()
            r,la,lc=refine(*get(B),*get(I),int(x[i-start,t[j]]))
            assert abs(la-z['LL'][i,j])<1e-4 and abs(lc-z['LLi'][i,j])<1e-4,(la,lc,z['LL'][i,j],z['LLi'][i,j])
            print(z['ids'][i],j,z['err'][i,j],r['err'],flush=True)
            for key,val in r.items():
                if key in z:z[key][i,j]=val
        np.savez_compressed(archive.with_suffix('.refined.npz'),**z)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=Path('../smol'))
    parser.add_argument('--instruct',type=Path,default=Path('../peers/instruct'))
    parser.add_argument('tags',nargs='+')
    go(parser.parse_args())

