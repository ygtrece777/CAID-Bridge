"""Paired outcomes for fixed operating budgets. Matplotlib with Times New Roman."""
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
root=Path(__file__).resolve().parent
data={(r['panel'],r['rule']):r for r in csv.DictReader((root/'outcomes.csv').open())}
dom=['M4','Novel','Wiki','News']
ink='#17243d';blue='#345b99';teal='#006C66';rust='#A94918'
mpl.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42,'font.size':9.3,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.linewidth':.55,'axes.edgecolor':'#505c6d','axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink})
fig,axs=plt.subplots(2,2,figsize=(6.22,3.14),gridspec_kw={'width_ratios':[1,1]})
fig.subplots_adjust(left=.185,bottom=.106,top=.819,right=.976,wspace=.13,hspace=.44)
def get(d,src,k):return float(data[d,'adaptive_'+src][k])/1.5
F=max(get(d,s,'FP'+a)for a in ['1','5']for d in dom for s in ['local','pool'])
top=max(10,np.ceil(F/5)*5)
for j,lim in enumerate(['1','5']):
 for i,k in enumerate(['TP','FP']):
  ax=axs[j,i]
  hi=100 if i==0 else top
  ax.set_xlim(-.035*hi,1.035*hi);ax.set_ylim(-.5,3.5)
  ax.set_yticks(range(4),['DX News','DX Wiki','DX Novel','M4 arXiv'] if not i else ['']*4)
  ax.set_xticks(np.linspace(0,hi,5) if i==0 else np.linspace(0,hi,6))
  ax.tick_params(axis='x',length=2.4,pad=2);ax.tick_params(axis='y',length=0,pad=3)
  if not j:ax.set_title(['(a)  True positive rate (%)','(b)  False positive rate (%)'][i],fontsize=10.2,weight='bold',pad=5)
  if not i:ax.set_ylabel(lim+'% limit',labelpad=5,fontsize=9.5,weight='bold')
  else:ax.axvline(int(lim),color=rust,linestyle=(0,(3,2)),lw=.85)
  for y,d in enumerate(dom[::-1]):
   l,r=[get(d,s,k+lim) for s in ['pool','local']]
   ax.hlines(y,0,hi,color='#e7ebf1',lw=.6)
   ax.plot([l,r],[y,y],color='#8493ac',lw=1.45)
   ax.plot(l,y,marker='o',mfc='white',mec=blue,ms=6,mew=1.15)
   ax.plot(r,y,marker='D',mfc=teal,mec='white',mew=.4,ms=4.35)
fig.legend(handles=[Line2D([],[],ls='',marker='o',ms=5.6,mfc='white',mec=blue,label='Pooled reference'),Line2D([],[],ls='',marker='D',color=teal,ms=4.4,label='Local reference'),Line2D([],[],ls='--',color=rust,lw=.9,label='Nominal FPR')],ncol=3,loc='upper center',frameon=False,handletextpad=.35,columnspacing=1.6,borderaxespad=.05)
fig.savefig(root/'shift.pdf',metadata={'CreationDate':None,'ModDate':None})
fig.savefig(root/'shift.png',dpi=175)
