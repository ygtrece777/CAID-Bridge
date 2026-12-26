"""Expected decisions over all uniformly drawn reference subsets (without replacement)."""
from audit import read,save,arr
import math,functools,numpy as np
@functools.lru_cache(None)
def prob(N,j,k):
 return sum(math.comb(j,i)*math.comb(N-j,99-i)for i in range(k))/math.comb(N,99)
src=read('source.csv');rows=read('heldout.csv')
res=[]
for dom in ['M4','Novel','Wiki','News']:
 cal=[r for r in rows if r['split']=='cal' and r['panel']==dom]
 test=[r for r in rows if r['split']=='test' and r['panel']==dom]
 for s,ref in [('local',cal),('pooled',src)]:
  for k in (1,5):
   values=[]
   for label in ('0','1'):
    q=arr([r for r in test if r['label']==label],'adaptive')
    r=arr(ref,'adaptive')
    values.append(sum(prob(len(r),int((r>=x).sum()),k)for x in q))
   res.append(dict(domain=dom,reference=s,nominal=k,FP=values[0],TP=values[1]))
save('subsets.csv',res)
for s in ('pooled','local'):
 for k in [1,5]:
  print(s,k,np.sum([[t['FP'],t['TP']] for t in res if t['nominal']==k and t['reference']==s],axis=0))
m=arr([r for r in rows if r['split']=='cal' and r['panel']=='M4'],'adaptive')
print('M4 calibration rank',sum(m>=m[17]),m[17],np.sort(m)[-10])
for name in ['adaptive','no_residual','Fast','LLi','Telescope','Bino']:
 print(name,np.mean([float(r['AUROC']) for r in read('outcomes.csv')if r['rule']==name+'_pool']))
