import csv,numpy as np,os,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
def read(p):
 with open(p,encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def write(p,rows):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def shift(z,k=32,start=0):return z[:,k:].mean(1)-z[:,start:k].mean(1)
def col(rows,k):return np.array([float(i[k]) for i in rows])
def aug(x,h):return np.column_stack([np.broadcast_to(h,(len(x),len(h))),x])
def robust(x):
 r=x-np.median(x,axis=1,keepdims=True)
 return r/np.maximum(np.median(abs(r),axis=1,keepdims=True),1e-8)
def rank(A):return (A>=A[:,[-1]]).mean(1)
def win(q):return (1+np.sign(q[1::2,None]-q[None,0::2]))*50
def check(x):
 assert np.isfinite(x).all()
 return x
def boot(W,counts):return ((counts@W)*counts).sum(1)/64**2
def run():
 m=read('results/manifest.csv')
 assert len(m)==768==len(set(r['digest']for r in m))
 if Path('private/predB.jsonl').exists():
  online=[json.loads(l)for l in open('private/predB.jsonl')]
  write('results/reference.csv',[dict(S=a['S'],D=a['D'])for a in online[:199]])
 ref=read('results/reference.csv')
 assert len(ref)==199
 auc=[];gaps=[];rates=[];rows=[]
 for key in ['360','1700','7000']:
  if not Path('results/scores'+key+'.csv').exists():continue
  r=read('results/scores'+key+'.csv')
  assert all(a['index']==b['index']==str(i)for i,(a,b)in enumerate(zip(r,m)))and len(r)==768
  x=Path('results/terms'+key+'.npz')
  if not x.exists():
   z=np.load('private/'+key+'_terms.npz')
   np.savez_compressed(x,**{f:z[f]for f in ['Familiar','Diff','LL']})
  a=np.load(x)
  u=a['Familiar'].astype(float);d=-a['Diff'].astype(float);v=u+d
  y={k:check(col(r,k)) for k in r[0]if k!='index'}
  ext=list(y)[:14]+list(y)[-4:]
  y.update(D=shift(v),D16=shift(v,16),D64=shift(v,64),Drop16=shift(v,32,16),DU=shift(u),DD=shift(d),DLL=shift(a['LL'].astype(float)),Early=v[:,:32].mean(1),Late=v[:,32:].mean(1),Pooled=v.mean(1))
  y['Policy']=np.where([a['domain']=='News'for a in m],y['D'],y['Adaptive'])
  if key=='360'and Path('private/predB.jsonl').exists():
   for k,h in [('Adaptive','S'),('D','D')]:np.testing.assert_array_equal(y[k][:256],col(online[199:],h))
  rng=np.random.default_rng(5201)
  for i in range(0,len(m),128):
   ix=slice(i,i+128);z=m[ix];meta=dict(size=key,domain=z[0]['domain'],model=z[0]['model'])
   assert all((a['domain'],a['model'],int(a['pair']),int(a['label']))==(meta['domain'],meta['model'],j//2,j%2)for j,a in enumerate(z))
   W={k:win(check(t[ix]))for k,t in y.items()}
   R={k:w.mean()for k,w in W.items()}
   auc.append({**meta,**R})
   best=max(ext,key=R.get)
   print(*meta.values(),'S D LL best',*[round(R[k],2)for k in ['Adaptive','D','LL']],best,round(R[best],2))
   for j in range(i,i+128):rows.append(dict(size=key,index=j,**{k:t[j]for k,t in y.items()if k not in r[0]}))
   if meta['domain']!='News':continue
   counts=rng.multinomial(64,np.full(64,1/64),size=2000)
   for k,w in W.items():
    vals=boot(W['D']-w,counts)
    low,high=np.percentile(vals,[2.5,97.5])
    gaps.append(dict(**meta,control=k,delta=R['D']-R[k],low=low,high=high))
   if key=='360':
    A=aug(y['Adaptive'][ix],col(ref,'S'));B=aug(y['D'][ix],col(ref,'D'))
    for k,t in [('S',A),('D',B),('Max',np.maximum(robust(A),robust(B)))]:
     for b in [1,5]:
      p=rank(t)<=b/100
      rates.append(dict(**meta,method=k,budget=b,fp=p[0::2].sum(),tp=p[1::2].sum()))
 write('results/auc.csv',auc);write('results/paired.csv',gaps);write('results/errors.csv',rates);write('results/derived.csv',rows)
if __name__=='__main__':run()
