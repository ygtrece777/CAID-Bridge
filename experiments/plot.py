from analysis import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ink='#17243d';blue='#345b99';teal='#006C66';rust='#A94918'
mpl.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42,'font.size':9.1,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.linewidth':.55,'axes.edgecolor':'#505c6d','axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink})
Z=[r for r in read('results/auc.csv')if r['domain']=='News']
P=[r for r in read('results/paired.csv')if r['control']=='Adaptive']
fig,axs=plt.subplots(1,2,figsize=(6.25,2.34),gridspec_kw={'width_ratios':[1,1]})
fig.subplots_adjust(left=.203,bottom=.20,top=.736,right=.985,wspace=.16)
for j,(ax,title)in enumerate(zip(axs,['(a)  News ranking','(b)  Paired change in AUROC'])):
 ax.set_title(title,weight='bold',size=10,pad=5)
 ax.set_ylim(5.55,-.55);ax.set_axisbelow(True)
 ax.grid(axis='x',color='#cdd5dd',linestyle=':',linewidth=.55)
 ax.set_yticks(range(6),['SmolLM2  360M','SmolLM2  1.7B','Falcon  7B']*2 if not j else [])
 ax.tick_params(axis='both',length=2,width=.6,pad=2.3)
 ax.axhline(2.5,c='#adbccc',lw=.65)
 ax.axvline(0 if j else 50,color='#637792',linestyle='--',lw=.8)
 ax.set_xlabel('AUROC (%)' if not j else 'Opening contrast minus original (points)',labelpad=1.3)
 if not j:
  ax.set_xlim(0,103);ax.set_xticks(range(0,101,20))
  for y,label in [(1,'Gemini'),(4,'Qwen')]:ax.text(-49,y,label,rotation=90,color=ink,fontsize=9.8,ha='center',va='center',weight='bold',clip_on=False)
 else:
  bound=np.array([float(r['low']) for r in P]+[0]);right=max(70,max(float(r['high']) for r in P))
  lo=min(-10,10*np.floor(bound.min()/10))
  ax.set_xticks(np.arange(20*np.ceil(lo/20),100,20));ax.set_xlim(lo,right+3)
 for y,i in enumerate([0,2,4,1,3,5]):
  z,p=Z[i],P[i]
  assert z['size']==p['size'] and z['model']==p['model']
  if not j:
   a,b=float(z['Adaptive']),float(z['D'])
   ax.plot([a,b],[y]*2,lw=1.45,c='#8ea2b5')
   ax.plot(a,y,'o',ms=4.6,mec=blue,mfc='white',mew=1.2)
   ax.plot(b,y,'D',ms=4.2,color=teal)
  else:
   a,b,c=map(float,[p['low'],p['delta'],p['high']]);col=rust if a<=0<=c else teal
   ax.errorbar(b,y,xerr=[[b-a],[c-b]],fmt='o',ms=4,color=col,capsize=2,lw=1.3)
legend=[Line2D([],[],marker='o',mfc='white',mec=blue,mew=1.2,ls='',label='Original score'),Line2D([],[],marker='D',color=teal,ls='',label='Opening contrast'),Line2D([],[],marker='o',color=teal,label='95% interval'),Line2D([],[],marker='o',color=rust,label='Interval spans zero')]
fig.legend(handles=legend,loc='upper center',frameon=False,ncol=4,handlelength=1.4,markerscale=.82,handletextpad=.46,columnspacing=1.5,bbox_to_anchor=(.51,1.022))
fig.savefig('news.pdf',metadata={'Creator':'Matplotlib','CreationDate':None,'Author':None})
fig.savefig('news.png',dpi=165)
