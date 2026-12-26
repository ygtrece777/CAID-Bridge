"""Recompute 20 reference configurations and fixed component interventions."""
from hidden45 import *
from safetensors.torch import load_file
from refine import refine
from lastde_run import statistic
from aggregation import aggregate
from exponent35 import score_adaptive
from resolution import resolve
import csv
def methods(a,x):
 s,credits,d=score_adaptive(a,x)
 u,v,w,rho=d['U'],d['V'],d['weight'],d['rho']
 A,C,H=a['FamiliarVar'],a['CPDVar'],a['Qcross']
 g=((C-A)/(2+C+A)).mean(1)
 J=.5*np.log1p(H.mean(1))-np.log1p((H-a['Familiar']).mean(1))
 out=aggregate(a)
 scores={k:out[k]for k in 'LL LLi LogRank LRR Entropy Fast FastI CPD CPDi NTS IRM LAPD Bino'.split()}
 scores['Telescope']=a['Telescope'].mean(1)
 scores.update(Adaptive=s,Quadratic=u+(v-u)/(1+rho**2),Lexical=u,Structural=v,Equal=(u+v)/2,NoAnchor=s-w*J,NoContrast=s-(1-w)*g,Reversed=s-2*(1-w)*g)
 for mode in ('NoResidual','NoContext','Fixed2'):
  scores[mode]=s+(1-w)*(resolve(a,x,mode)[2]['lexical']+g-u)
 scores['DropMax']=s-credits[np.arange(len(s)),np.abs(credits).argmax(1)]
 return scores
@torch.inference_mode()
def run(key):
 z=inputs(key)
 X=z['x'];n=len(X)
 dev='cuda'
 torch.manual_seed(202645)
 full=[];local=[];ix=[];head=[]
 for j in [0,1]:
  name0=name(key,j)
  full.append(np.load(name0+'.npy',mmap_mode='r'))
  arr=np.load(name0+'local.npz')
  local.append(torch.from_numpy(arr['hidden']).view(torch.bfloat16).to(dev))
  ix.append(torch.tensor(arr['ix'],device=dev))
  head.append(load_file(name0+'.safetensors',device=dev)['head'])
 aux=dict(np.load(name(key,0)+'extra.npz')) if Path(name(key,0)+'extra.npz').exists() else {}
 def pred(j,i,end):
  hidden=torch.from_numpy(full[j][i:end].copy()).view(torch.bfloat16).to(dev,non_blocking=True)
  def logits(h):return torch.nn.functional.linear(h.flatten(0,1),head[j]).float().log_softmax(-1)
  h=logits(hidden[:,1:])
  h=h.reshape(len(hidden),127,-1)
  return h[:,:-1].flatten(0,1),logits(local[j][ix[j][i:end]]),h
 torch.cuda.reset_peak_memory_stats()
 start=sync();buf=[];ex=[];hard=0;times=[]
 batch=6 if key!='7000' else 4
 for i in range(0,n,batch):
  end=min(i+batch,n);l=end-i
  timer=sync()
  y=torch.tensor(X[i:end,2:],device=dev).flatten()
  a,b,h=pred(0,i,end)
  tel=-h[:,1:].gather(2,y.view(l,126,1)).flatten()
  c,d,_=pred(1,i,end)
  del h,_
  out=evaluate(a,b,c,d,y,9)
  out['Telescope']=tel
  bad=((out['err']>1e-4)|(out['jensen'].abs()>1e-4)|~out['err'].isfinite()).nonzero().flatten().tolist()
  for m in bad:
   val,_,_=refine(a[m],b[m],c[m],d[m],int(y[m]));hard+=1
   for k,r in val.items():
    if k in out:out[k][m]=float(r)
  buf.append(torch.stack(list(out.values()),1).reshape(l,126,-1).cpu().numpy())
  times.append(sync()-timer)
  ll=out['LL'].view(l,126)
  del b,c,d
  choices=torch.multinomial(a.exp(),100,replacement=True)
  sample=a.gather(1,choices).view(l,126,100)
  R=2*torch.logsumexp(.5*a,-1).view(l,126)
  low,idx=ll.topk(19,largest=False)
  glob=R.gather(1,idx).mean(1)
  rand=sample.topk(19,dim=1,largest=False).values.mean(1)
  norm=(low.mean(1)-rand.mean(1))/rand.std(1)
  paths=torch.cat([ll[:,:,None],sample],2).transpose(1,2).contiguous()
  raw=statistic(ll,3,10,5)
  s=statistic(paths.flatten(0,1),4,8,15).reshape(l,101)
  plus=(s[:,0]-s[:,1:].mean(1))/s[:,1:].std(1)
  ex.append(torch.stack([raw,plus,(low.mean(1)+glob)/2,(norm+glob)/2],1).cpu().numpy())
  del a
  if i%120==0:print(key,i,round(sync()-start,2),hard,round(torch.cuda.max_memory_allocated()/2**20),flush=True)
 data=np.concatenate(buf)
 assert np.isfinite(data).all()
 a=dict(zip(out,data.transpose(2,0,1).astype(float)))
 scores=methods(a,z['starts'][:,2:128])
 scores.update(dict(zip(['Lastde','Lastde++','Uncertainty','UncertaintyPP'],np.concatenate(ex).T)))
 if 'tw' in aux:scores['TCD']=(aux['tw']*a['LL']).sum(1)
 if 'ce' in aux:scores['HALO']=a['LL'].mean(1)/aux['ce']
 print('nonfinite',[(k,np.sum(~np.isfinite(v)))for k,v in scores.items()if not np.isfinite(v).all()])
 timing=dict(peak=torch.cuda.max_memory_allocated()/2**20,elapsed=sync()-start,scoring=sum(times),fallback=hard,maxerr=float(a['err'].max()),maxgap=float(abs(a['jensen']).max()))
 print(timing,flush=True)
 np.savez('private/'+key+'_terms.npz',**dict(zip(out,data.transpose(2,0,1))))
 Path('results/cost'+key+'.json').write_text(json.dumps([json.loads(Path(name(key,j)+'.json').read_text()) for j in range(2)]+[timing]))
 with open('results/scores'+key+'.csv','w',newline='')as f:
  w=csv.writer(f);w.writerow(['index']+list(scores))
  w.writerows(zip(z['idx'],*scores.values()))
if __name__=='__main__':run(sys.argv[1])
