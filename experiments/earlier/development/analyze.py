"""Run python analyze.py with NumPy and Matplotlib, using Times New Roman for export."""
import csv
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def write(name,records):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

records=read('passages.csv')
panels=list(dict.fromkeys(r['panel'] for r in records))
methods=['adaptive','R','Telescope','Bino','Fast']
def wins(scores):
    human,machine=np.split(scores,2)
    return (1+np.sign(machine[:,None]-human[None,:]))/2

def detected(scores,percent):
    human,machine=np.split(scores,2)
    limit=int(np.floor(len(human)*percent/100+1e-10))
    return machine>np.sort(human)[-1-limit]

# Every attainable false-positive budget up to 10% in every panel.
grid={0.,1.,5.,10.}
for p in panels:
    n=sum(r['label']=='0' and r['panel']==p for r in records)
    grid.update(100*k/n for k in range(n//10+1))
grid=sorted(grid)
curves={m:[] for m in methods}
orders=[]
overlap=[]
rng=np.random.default_rng(4401)
draws={}
for panel in panels:
    rows=sorted([r for r in records if r['panel']==panel],key=lambda r:(int(r['label']),int(r['pair'])))
    n=len(rows)//2
    assert [r['pair'] for r in rows[:n]]==[r['pair'] for r in rows[n:]]
    scores={k:np.array([float(r[k]) for r in rows]) for k in methods+['lexical','no_residual']}
    for k in methods:
        curves[k].append([100*detected(scores[k],x).mean() for x in grid])
    for limit in [1,5]:
        adaptive=detected(scores['adaptive'],limit)
        for compare in ['Bino','Telescope','R']:
            base=detected(scores[compare],limit)
            overlap.append(dict(panel=panel,limit=limit,ref=compare,n=n,both=sum(base&adaptive),
                           adaptive_only=sum(adaptive&~base),ref_only=sum(base&~adaptive),neither=sum(~base&~adaptive)))
    idx=rng.integers(n,size=(2000,n))
    counts=np.array([np.bincount(i,minlength=n) for i in idx],float)
    for compare in ['no_residual','lexical','R']:
        diff=wins(scores['adaptive'])-wins(scores[compare])
        gain=100*np.maximum(diff,0).mean()
        loss=100*np.maximum(-diff,0).mean()
        # Paired bootstrap with the same multiplicity for the two members of each source pair.
        sample=100*np.einsum('ij,ij->i',counts@diff,counts)/n**2
        draws.setdefault(compare,[]).append(sample)
        low,high=np.percentile(sample,[2.5,97.5])
        orders.append(dict(panel=panel,ref=compare,comparisons=n*n,gain=gain,loss=loss,delta=gain-loss,low=low,high=high))
for k in draws:
    r=[x for x in orders if x['ref']==k]
    g,h=np.mean([[x['gain'],x['loss']] for x in r],0)
    lo,hi=np.percentile(np.mean(draws[k],0),[2.5,97.5])
    orders.append(dict(panel='Mean',ref=k,comparisons='',gain=g,loss=h,delta=g-h,low=lo,high=hi))
write('reordering.csv',orders)
write('detections.csv',overlap)
curve={k:np.mean(curves[k],axis=0) for k in methods}
write('recall.csv',[dict(budget=x,**{k:y[i] for k,y in curve.items()}) for i,x in enumerate(grid)])
a=read('panels.csv')
values={(r['panel'],r['code']):np.array([float(r[k])for k in ('AUROC','TPR@1%FPR','TPR@5%FPR')]) for r in a}
for k in methods:
    for i,p in enumerate(panels):
        np.testing.assert_allclose([curves[k][i][grid.index(x)] for x in [1,5]],values[p,k][1:])
external=sorted({k for p,k in values if k not in ['R','adaptive']})
assert len(external)==20
summary=[]
for omit in ['None','HC3','M4-arXiv','DX','WritingPrompts','XSum','Both GPT-4']:
    keep=[p for p in panels if p!=omit and not (omit=='DX' and p in panels[2:8]) and not (omit=='Both GPT-4' and p in panels[8:])]
    avg=lambda k:np.mean([values[p,k] for p in keep],0)
    baseline=np.stack([avg(k) for k in external])
    for j,metric in enumerate(['AUROC','TPR1','TPR5']):
        best=baseline[:,j].argmax()
        summary.append(dict(omitted=omit,n=len(keep),metric=metric,adaptive=avg('adaptive')[j],best=external[best],external=baseline[best,j],gap=avg('adaptive')[j]-baseline[best,j]))
write('sensitivity.csv',summary)
for r in summary:print(r['omitted'],r['metric'],r['best'],round(r['adaptive'],2),round(r['gap'],2))
for r in orders:
    if r['ref']=='no_residual' or r['panel']=='Mean':print(r['panel'],r['ref'],*[round(r[k],2)for k in ['gain','loss','delta','low','high']])
for k,y in curve.items():print(k, y[[grid.index(x)for x in (0,1,5,10)]].round(2))
for k in ['Bino','Telescope']:
    for t in [1,5]:
        print(k,t,np.sum([[r[i]for i in ['both','adaptive_only','ref_only','neither']]for r in overlap if r['limit']==t and r['ref']==k],0))

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
findfont('Times New Roman',fallback_to_default=False)
mpl.rcParams.update({'font.family':'Times New Roman','font.size':9.4,'axes.titlesize':10.3,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'axes.edgecolor':'#526176','pdf.fonttype':42,'axes.labelcolor':'#16283e','text.color':'#16283e','xtick.color':'#213249','ytick.color':'#213249','xtick.major.size':2.6,'ytick.major.size':2.6})
blue,red,green,gray,purple='#244c98','#b64b1d','#116f61','#526179','#814c98'
def save(fig,name):
    fig.savefig(root/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(root/(name+'.png'),dpi=195)
    plt.close(fig)
fig,ax=plt.subplots(figsize=(3.53,2.44))
fig.subplots_adjust(left=.148,right=.959,top=.772,bottom=.195)
ax.set_axisbelow(True)
ax.grid(axis='y',lw=.55,color='#b9c6d3',ls=':')
for x in [1,5]:
    ax.axvline(x,color=gray,ls=(0,(3,2)),lw=.75)
for k,name,c,ls,sym in [('adaptive','CAID-Bridge',blue,'-','o'),('Bino','Binoculars',purple,'--','s'),('Telescope','Telescope',red,'-.','^'),('Fast','Fast-DetectGPT',green,':','D')]:
    ax.plot(grid,curve[k],label=name,color=c,drawstyle='steps-post',ls=ls,lw=1.55 if k=='adaptive' else 1.2,marker=sym,markevery=[grid.index(1),grid.index(5)],ms=4.4,mec='white',mew=.45)
ax.set(xticks=[0,1,3,5,7,10],yticks=[0,20,40,60,80],xlim=(0,10),ylim=(0,91),xlabel='False positive limit (%)',ylabel='Mean recall (%)')
fig.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=2,fontsize=8.8,frameon=False,columnspacing=1.05,handletextpad=.4,labelspacing=.28,borderaxespad=.05)
save(fig,'recall44')
fig,axes=plt.subplots(1,2,figsize=(7.18,3.14),sharey=True)
fig.subplots_adjust(left=.15,right=.985,top=.792,bottom=.155,wspace=.12)
r=[x for x in orders if x['ref']=='no_residual']
y=np.arange(len(r))
labels=['HC3','M4 arXiv','DX Academic','DX SEO','DX Novel','DX Webtext','DX Wiki','DX News','Writing','XSum','Mean']
for ax in axes:
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#c3cfdd',lw=.6,ls=':')
    ax.axhspan(9.49,10.6,color='#e6eff8',zorder=-2)
    ax.axvline(0,color=gray,lw=.8)
    ax.set_ylim(10.6,-.6)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0)
axes[0].set_yticks(y,labels)
ax=axes[0]
ax.set_title('(a)  Changes in pairwise ordering')
ax.barh(y,[-v['loss'] for v in r],height=.61,color=red,label='Correct to incorrect')
ax.barh(y,[v['gain'] for v in r],height=.61,color=blue,label='Incorrect to correct')
ax.set(xticks=[-20,-15,-10,-5,0,5,10,15],xticklabels=[20,15,10,5,0,5,10,15],xlim=(-20.3,15.3),xlabel='Share of comparisons (%)')
ax=axes[1]
ax.set_title('(b)  Net change in AUROC')
for i,row in enumerate(r):
    ax.plot([row['low'],row['high']],[i,i],color=green,lw=1.3,marker='|',ms=4)
    ax.plot(row['delta'],i,marker='D' if i==10 else 'o',ms=4.8,color=green,mec='white',mew=.4)
    if i in [2,4,6,7,10]:
        ax.text(row['low']-1.2 if row['delta']>0 else row['high']+1.2,i,f"{row['delta']:+.2f}",ha='right' if row['delta']>0 else 'left',va='center',fontsize=8.7,color='#163349',bbox=dict(fc='white' if i!=10 else '#e6eff8',ec='none',pad=.04))
ax.set(xticks=[-20,-10,0,10],xlim=(-21.4,17.4),xlabel='Full minus ablated (points)')
from matplotlib.lines import Line2D
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles+[Line2D([],[],marker='o',color=green,lw=1.2,ms=4)],labels+['Net change and 95% interval'],ncol=3,frameon=False,loc='upper center',borderaxespad=.1,handletextpad=.5)
save(fig,'reorder44')
