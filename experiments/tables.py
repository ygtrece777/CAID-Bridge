from analysis import *
data=read('results/auc.csv')
assert len(data)==18
names={'LL':'Log likelihood','LLi':'LL (Inst.)','LogRank':'Log rank','LRR':'LRR','Entropy':'Neg. entropy','Fast':'Fast-DetectGPT','FastI':'Fast (Inst.)','CPD':'CPD','CPDi':'CPD (Inst.)','NTS':'NTS','IRM':'IRM','LAPD':'LAPD','Bino':'Binoculars','Telescope':'Telescope','Lastde':'Lastde','Lastde++':'Lastde++','Uncertainty':'Uncertainty','UncertaintyPP':'Uncertainty++','Adaptive':'Original $S$','D':'Contrast $D$','Policy':'Domain rule'}
def val(v):return f'{v:.2f}'
zs={}
for k in names:
 x=col(data,k).reshape(3,6)
 zs[k]=np.r_[x[:,:2].T.ravel(),x[:,2:].mean(1),x.mean(1)]
 print(k,'means',*(val(x)for x in zs[k][-3:]))
best=np.max([zs[k]for k in names],axis=0)
with open('comparisons.tex','w')as f:
 for k,lab in names.items():
  if k=='Adaptive':print(r'\midrule',file=f)
  def fmt(x,b):return r'\textbf{'+val(x)+'}'if x==b else val(x)
  print(lab+' & '+' & '.join(fmt(x,b)for x,b in zip(zs[k],best))+r' \\',file=f)
with open('diagnostics.tex','w')as f:
 for k,lab in [('Adaptive','Original $S$'),('Pooled',r'Mean $v$'),('Early',r'Opening only ($-\bar v_E$)'),('Late',r'Later only ($\bar v_L$)'),('DLL',r'Change in log likelihood'),('DU',r'Change in $u$'),('DD',r'Change in $-\delta$'),('D16',r'Cut at 16'),('D64',r'Cut at 64'),('Drop16',r'Exclude targets 1--16'),('D',r'Contrast $D$ (cut at 32)')]:
  if k in ['DLL','D16','D']:print(r'\midrule',file=f)
  x=col(data[:2],k)
  if k=='Early':x=100-x
  print(lab+' & '+' & '.join(map(val,x))+r' \\',file=f)
