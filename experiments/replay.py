from analysis import *
import json,re
f=Path('results/matched.csv')
if not f.exists():
 orig=[json.loads(l) for l in open('private/predB.jsonl')]
 low=[json.loads(l) for l in open('private/lowpredB.jsonl')]
 raw=json.loads(Path('private/text.json').read_bytes())[:256]
 assert len(orig)==455 and len(low)==256 and [r['id']for r in low]==[r['id']for r in orig[199:]]
 rows=[]
 for i,r in enumerate(orig):
  j=i-199
  cap=np.mean([u[0].isupper() for u in re.findall('[A-Za-z]+',raw[j])[:12]])if j>=0 else ''
  rows.append(dict(index=j,S=r['S'],D=r['D'],Slower=low[j]['S'] if j>=0 else '',Dlower=low[j]['D']if j>=0 else '',caps=cap))
 write(f,rows)
r=read(f);new=r[199:];ref=r[:199];pre=read('results/derived.csv')[:256]
for k,s in [('D',pre),('Adaptive',read('results/scores360.csv')[:256])]:
 dif=abs(col(s,k)-col(new,'S' if k=='Adaptive' else 'D'))
 print(k,'mean / max abs disagreement:',dif.mean(),dif.max())
responses=[]
for j,g in enumerate(['Gemini','Qwen']):
 t=new[j*128:j*128+128]
 for k in ('S','D','Slower','Dlower','caps'):
  y=col(t,k);p=win(y).mean()
  out=dict(generator=g,rule=k,auc=p,fp1='',tp1='',fp5='',tp5='')
  if k in ('S','D'):
   a=aug(y,col(ref,k))
   for budget in [1,5]:
    mask=rank(a)<=budget/100
    out['tp'+str(budget)]=mask[1::2].sum()
    out['fp'+str(budget)]=mask[::2].sum()
  responses.append(out)
  print(g,k,round(p,2),list(out.values())[3:])
write('results/format.csv',responses)
