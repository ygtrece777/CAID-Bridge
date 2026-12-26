"""Export only scores, panel labels and fresh anonymous pair numbers."""
import numpy as np,csv
from exponent35 import score_adaptive
from resolution import resolve
from pathlib import Path
def read(p):
 with open(p,encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def save(p,rows):
 with open(p,'w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def source():
 old=read('../caid44/analysis/passages.csv')
 ll=read('../caid36/results/scores25.csv')
 human=[]
 for panel in dict.fromkeys(x['panel'] for x in old):
  data=sorted([r for r in ll if r['panel']==panel and r['n']=='128' and r['label']=='0'],key=lambda r:r['group'])
  prev=sorted([r for r in old if r['panel']==panel and r['label']=='0'],key=lambda r:int(r['pair']))
  assert len(data)==len(prev)
  for r,x in zip(prev,data):
   assert all(abs(float(r[k])-float(x[k]))<1e-5 for k in ['Telescope','Bino','Fast'])
   human.append(dict(panel=panel,adaptive=r['adaptive'],no_residual=r['no_residual'],LLi=x['LLi'],Fast=r['Fast'],Bino=r['Bino'],Telescope=r['Telescope']))
 assert len(human)==1372
 save('source.csv',human)
def hold():
 rows=read('split.csv')
 z=np.load('hold.npz')
 np.testing.assert_array_equal([r['id'] for r in rows],z['ids'])
 np.testing.assert_array_equal(z['t'],np.arange(2,128))
 assert (z['lengths']==128).all()
 x=np.load('starts.npy')[:,2:].astype(float)
 keys='Familiar Qcross CAID zCAID CPD FamiliarVar LocalNullVar zCAIDVar CPDVar Diff'.split()
 a={k:z[k].astype(float) for k in keys}
 S,credits,d=score_adaptive(a,x)
 _,parts,_=resolve(a,x,'Gate0')
 R=(1-d['weight'])*parts['preference'].sum(1)
 s0=S-R
 g=((a['CPDVar']-a['FamiliarVar'])/(2+a['CPDVar']+a['FamiliarVar'])).mean(1)
 np.testing.assert_allclose(s0,S+(1-d['weight'])*(resolve(a,x,'NoResidual')[2]['lexical']+g-d['U']),atol=1e-11)
 t={k:z[k].astype(float)for k in ['LLi','Cross','Telescope','Fast','FastVar']}
 vals=dict(adaptive=S,no_residual=s0,LLi=t['LLi'].mean(1),Fast=t['Fast'].sum(1)/np.sqrt(t['FastVar'].sum(1)),Bino=t['LLi'].mean(1)/t['Cross'].mean(1),Telescope=t['Telescope'].mean(1))
 assert np.isfinite(list(vals.values())).all()
 save('heldout.csv',[{**row,**{k:v[j] for k,v in vals.items()}} for j,row in enumerate(rows)])
if __name__=='__main__':
 import sys
 if 'source' in sys.argv: source()
 else:hold()
