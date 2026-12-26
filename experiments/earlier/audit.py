"""Run with Python 3.10+ and NumPy in the extracted evidence folder."""
import numpy as np
import csv
from pathlib import Path
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
 with open(p,'w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def augmented(ref,x):
 return np.column_stack([np.broadcast_to(ref,(len(x),len(ref))),x])
def one_sided(A):
 return (A>=A[:,[-1]]).mean(axis=1)
def robust(A):
 B=A-np.median(A,axis=1,keepdims=True)
 return B/np.maximum(1e-8,np.median(abs(B),axis=1,keepdims=True))
def auc(x):
 u,v=np.split(x,2);return 100*np.mean((1+np.sign(v[:,None]-u[None,:]))*.5)
def arr(rows,k):return np.array([float(r[k]) for r in rows])
def run():
 source=read('source.csv');allrows=read('heldout.csv')
 methods=['adaptive','no_residual','Telescope','Bino','Fast','LLi']
 rng=np.random.default_rng(4404)
 totals=[];pred=[];intervals=[];all_d=[]
 assert len(set(x['id'] for x in allrows))==len(allrows)
 for d in dict.fromkeys(x['panel'] for x in allrows):
  cal=[r for r in allrows if r['panel']==d and r['split']=='cal']
  test=sorted([r for r in allrows if r['panel']==d and r['split']=='test'],key=lambda r:(int(r['label']),int(r['pair'])))
  n=len(test)//2
  assert [x['pair'] for x in test[:n]]==[x['pair'] for x in test[n:]]
  assert set(x['pair']for x in cal).isdisjoint(x['pair'] for x in test)
  assert all(r['label']=='0'for r in cal)
  assert len(cal)==199 and n==150 and len(source)==1372
  q={};ranks={}
  for k in methods:
   x=arr(test,k);c=arr(cal,k);ref=arr(source,k)
   q[k+'_pool']=one_sided(augmented(ref,x))
   q[k+'_local']=one_sided(augmented(c,x))
   for limit in [1,5]:
    for name,v in [('pool',ref),('local',c)]:
     cut=np.sort(v)[-((len(v)+1)*limit//100)]
     np.testing.assert_array_equal(q[k+'_'+name]<=limit/100,x>cut)
   ranks[k]=auc(x)
  A=augmented(arr(cal,'adaptive'),arr(test,'adaptive'))
  B=augmented(arr(cal,'no_residual'),arr(test,'no_residual'))
  q['two']=one_sided(abs(robust(A)))
  q['joint']=one_sided(np.maximum(robust(B),abs(robust(A-B))))
  for i,t in enumerate(test):
   pred.append(dict(panel=d,pair=t['pair'],label=t['label'],**{k:v[i] for k,v in q.items()}))
  for k,p in q.items():
   y=dict(panel=d,rule=k,AUROC=ranks.get(k.rsplit('_',1)[0],''))
   for limit in [1,5]:
    fp,tp=np.split(p<=limit/100,2)
    y['FP'+str(limit)]=int(fp.sum());y['TP'+str(limit)]=int(tp.sum())
   totals.append(y)
  diffs=[]
  for k,l in [('adaptive_local','adaptive_pool'),('joint','adaptive_local'),('joint','two')]:
   for limit in [1,5]:
    diffs.append(((q[k]<=limit/100).astype(float)-(q[l]<=limit/100).astype(float)).reshape(2,n))
  diff=np.stack(diffs).reshape(12,n)
  samples=diff[:,rng.integers(n,size=(5000,n))].mean(2)*100
  all_d.append(samples)
  for i,(obs,dist) in enumerate(zip(diff,samples)):
   intervals.append(dict(panel=d,contrast=['local-pool','joint-local','joint-two'][i//4],limit=[1,5][i//2%2],metric=['FPR','TPR'][i%2],change=obs.mean()*100,lo=np.percentile(dist,2.5),hi=np.percentile(dist,97.5)))
 for i,dist in enumerate(np.mean(all_d,axis=0)):
  intervals.append(dict(panel='Mean',contrast=['local-pool','joint-local','joint-two'][i//4],limit=[1,5][i//2%2],metric=['FPR','TPR'][i%2],change=np.mean([r['change'] for r in intervals[i:48:12]]),lo=np.percentile(dist,2.5),hi=np.percentile(dist,97.5)))
 save('outcomes.csv',totals);save('ranks.csv',pred);save('intervals.csv',intervals)
 print('panels',len(all_d),'tests',len(pred))
 for k in q:
  print(k,np.sum([[r[c] for c in ('FP1','TP1','FP5','TP5')] for r in totals if r['rule']==k],axis=0))
if __name__=='__main__':run()
