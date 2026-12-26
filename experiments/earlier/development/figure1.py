from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import csv
B=Path(__file__).resolve().parent
p=B
p.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42,'axes.linewidth':.65})
r={i['panel']:i for i in csv.DictReader((B/'reordering.csv').open(encoding='utf-8-sig')) if i['ref']=='no_residual'}
blue='#294e87'; teal='#09685F'; rust='#AD481A'; ink='#152338';gray='#526378'
fig=plt.figure(figsize=(3.13,2.44))
ax=fig.add_axes([.31,.183,.672,.645])
ax.set(xlim=(34,106),ylim=(-.58,2.62))
ax.spines[['left','right','top']].set_visible(False)
ax.spines['bottom'].set_color(gray)
ax.set_xticks([40,50,60,70,80,90,100])
ax.set_yticks([2,1,0],['M4 arXiv','DX Academic','DX News'])
ax.tick_params(axis='both',labelsize=9,length=2,pad=2,colors=ink)
ax.tick_params(axis='y',length=0,pad=3)
ax.set_xlabel('AUROC (%)',fontsize=10,labelpad=.5,color=ink)
ax.axvline(50,color='#8C96AD',lw=.65,ls=(0,(3,2)))
for y,key,first,last in [(2,'M4-arXiv',98.69,98.64),(1,'Academic',88.90,98.63),(0,'News',61.50,45.95)]:
    ax.plot([34,105],[y,y],lw=.5,color='#DEDFE6',zorder=0)
    delta=float(r[key]['delta'])
    c=rust if delta<-1 else (teal if delta>1 else gray)
    if abs(delta)>1:
        ax.annotate('',xy=(last,y),xytext=(first,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.3,shrinkA=0,shrinkB=1,mutation_scale=8))
    ax.plot(first,y,'o',mec=blue,mfc='white',ms=5.4,mew=1.1,zorder=4)
    ax.plot(last,y,'D',mec='white',mfc=teal,ms=4.6,mew=.45,zorder=5)
    ax.text(first,y+.175,f'{first:.2f}',ha='center',va='bottom',size=8.2,color=blue)
    ax.text(last,y-.163,f'{last:.2f}',ha='center',va='top',size=8.3,color=teal,weight='bold')
    ax.text(40 if y!=0 else 89,y+.01,f'{delta:+.2f}'.replace('-','−'),ha='left' if y!=0 else 'center',va='center',bbox=dict(facecolor='white',edgecolor='none',pad=.7),color=c,size=10.2,weight='bold')
ax.plot([],[],'o',mec=blue,mfc='white',ms=5.4,mew=1.1,label='Without correction')
ax.plot([],[],'D',mec='white',mfc=teal,ms=5.7,mew=.4,label='CAID-Bridge')
fig.legend(loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.01),handletextpad=.25,handlelength=1,columnspacing=1,fontsize=9.5)
fig.savefig(p/'mechanism.pdf',metadata={'CreationDate':None,'ModDate':None})
