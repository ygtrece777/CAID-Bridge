from analysis import *
results=[]
for k,cmp in [('360','Telescope'),('1700','Telescope'),('7000','UncertaintyPP')]:
 r=read('results/scores'+k+'.csv');v=[z for z in read('results/derived.csv')if z['size']==k]
 rng=np.random.default_rng(5201)
 S=col(r,'Adaptive');ext=col(r,cmp);pol=col(v,'Policy')
 alt=col(r,'NoResidual')
 panels=[]
 for i in range(0,len(r),128):
  ix=slice(i,i+128)
  c=rng.multinomial(64,np.full(64,1/64),size=2000)
  w=np.stack([win(p[ix])for p in [S,pol,ext,alt]])
  panels.append(np.stack([np.r_[x.mean(),boot(x,c)] for x in w]))
 for j,l in [(0,2),(1,0),(0,3)]:
  gap=np.mean([a[j]-a[l]for a in panels],axis=0);lo,hi=np.percentile(gap[1:],[2.5,97.5])
  names=['S','Policy',cmp,'NoResidual']
  results.append(dict(size=k,score=names[j],control=names[l],gap=gap[0],low=lo,high=hi))
  print(k,names[j],names[l],*[round(x,2)for x in [gap[0],lo,hi]])
write('results/macro.csv',results)
