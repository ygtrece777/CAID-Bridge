"""Custodian only. No third-party imports. Use after sealing predictions."""
import argparse,sys,json,csv,math,collections
from pathlib import Path
sys.dont_write_bytecode=True
from integrity import verify,digest
def ranks(h,m):
 c=collections.Counter(h);d=collections.Counter(m)
 prior=hits=0
 for x in sorted(set(c)|set(d)):
  hits+=d[x]*(prior+.5*c[x]);prior+=c[x]
 return hits/(len(h)*len(m))
def grade(pred,gold):
 recpath=Path(str(pred)+'.receipt.json')
 r=json.loads(recpath.read_text('utf8'))
 if r['manifest']!=verify() or r['predictions']!=digest(pred):raise ValueError('Receipt mismatch')
 rows=[json.loads(t) for t in pred.read_text('utf8').splitlines()]
 if len(rows)!=r['count'] or len({z['id'] for z in rows})!=len(rows):raise ValueError('Invalid id list')
 with gold.open(encoding='utf-8-sig',newline='')as f:g=list(csv.DictReader(f))
 if not g or len(g)!=len(rows)or {t['id']for t in g}!={z['id']for z in rows}:raise ValueError('ID sets differ')
 by={x['id']:x for x in rows}
 refs=collections.defaultdict(list);panels=collections.defaultdict(list)
 for v in g:
  x=by[v['id']]
  if x['domain']!=v['domain']or not all(math.isfinite(x[k]) for k in ('S','D','policy'))or x['policy']!=x['D' if x['domain']=='news'else 'S']:raise ValueError('Inconsistent domain or score')
  if v['role']=='cal' and v['label']=='0':refs[v['domain']].append(x)
  elif v['role']=='test'and v['label']in ('0','1') and v['panel']:panels[(v['domain'],v['panel'])].append((x,int(v['label'])))
  else:raise ValueError('Invalid gold row')
 result=[]
 if not panels:raise ValueError('Test set is empty')
 for (d,p),items in sorted(panels.items()):
  for k in ('S','D','policy'):
   h,m=[[x[k]for x,l in items if l==y]for y in [0,1]]
   if not h or not m:raise ValueError('Both classes required per panel')
   ref=sorted([x[k]for x in refs[d]],reverse=True)
   row=dict(domain=d,panel=p,score=k,human=len(h),machine=len(m),cal=len(ref),AUROC=ranks(h,m))
   for pct in (1,5):
    j=(len(ref)+1)*pct//100
    if j==0:
     row[str(pct)]=None;continue
    cut=ref[j-1];fp=sum(x>cut for x in h);tp=sum(x>cut for x in m)
    row[str(pct)]=dict(cut=cut,FP=fp,TP=tp,FPR=fp/len(h),TPR=tp/len(m))
   result.append(row)
 return dict(receipt=digest(recpath),sealed_run=r,gold=digest(gold),panels=result)
if __name__=='__main__':
 a=argparse.ArgumentParser()
 for k in ['pred','gold','report']:a.add_argument(k,type=Path)
 p=a.parse_args();report=grade(p.pred,p.gold)
 with p.report.open('x',encoding='utf8')as f:json.dump(report,f,indent=2,allow_nan=False)
 print('Scored panels:',len(report['panels'])//3)
