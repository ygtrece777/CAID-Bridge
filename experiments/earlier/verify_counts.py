"""Independent check using only the Python standard library."""
from csv import DictReader
from collections import Counter
from math import isclose
from statistics import median
def read(k):
 with open(k+'.csv',encoding='utf8') as f:return list(DictReader(f))
data=read('heldout')
source=read('source')
out=read('outcomes')
def arr(v,r):
 b=[float(t['adaptive'])-float(t['no_residual']) if r=='residual' else float(t[r])for t in v]
 m=median(b); s=max(1e-8,median([abs(x-m) for x in b]))
 return [(x-m)/s for x in b]
for panel in sorted(set(t['panel'] for t in data)):
 c=[t for t in data if t['panel']==panel and t['split']=='cal']
 z=[t for t in data if t['panel']==panel and t['split']=='test']
 assert len(c)==199 and Counter(t['label']for t in z)=={'0':150,'1':150}
 for rule in [u for u in out if u['panel']==panel]:
  k=rule['rule']
  if k not in ['joint','two']:
   name,ref=k.rsplit('_',1)
   a=sorted([float(r[name])for r in (source if ref=='pool' else c)],reverse=True)
   human=[float(t[name]) for t in z if t['label']=='0']
   gen=[float(t[name])for t in z if t['label']=='1']
   auc=sum((y>x)+.5*(y==x) for x in human for y in gen)/225
   assert isclose(auc,float(rule['AUROC']),abs_tol=1e-9)
   for q in [1,5]:
    threshold=a[(len(a)+1)*q//100-1]
    assert sum(x>threshold for x in human)==int(rule['FP'+str(q)])
    assert sum(x>threshold for x in gen)==int(rule['TP'+str(q)])
  else:
   counts=Counter()
   for v in z:
    W=c+[v]
    scores=list(map(abs,arr(W,'adaptive'))) if k=='two' else [max(x,abs(y)) for x,y in zip(arr(W,'no_residual'),arr(W,'residual'))]
    rank=sum(y>=scores[-1] for y in scores)
    for q in [1,5]:
     if rank<=q*2:counts[('FP'if v['label']=='0' else 'TP')+str(q)]+=1
   for col in ['FP1','TP1','FP5','TP5']:assert counts[col]==int(rule[col])
print(len(out),'rows verified')
