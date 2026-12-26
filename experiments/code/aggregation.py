import numpy as np
def aggregate(v):
    def m(x):return v[x].mean(1)
    def z(x):return v[x].sum(1)/np.maximum(v[x+'Var'].sum(1),1e-12)**.5
    res={k:m(k) for k in 'LL LLi LogRank Entropy IRM LocalIRM Diff Q0 CAID Main KL KL0 totalKL fitKL'.split()}
    res.update({k:z(k)for k in 'Fast FastI CPD CPDi LAPD zIRM zCAID zMain'.split()})
    res['LRR']=m('LL')/np.minimum(m('LogRank'),-1e-8)
    res['Bino']=m('LLi')/m('Cross')
    res['NTS_Pool']=(np.abs(m('ts'))-m('tm'))/np.maximum(m('tv')-m('tm')**2,1e-12)**.5
    res['NTS']=(np.abs(m('ts'))-m('tm'))/np.sqrt(np.maximum(v['tv']-v['tm']**2,0)).mean(1).clip(1e-12)
    res['Sum']=res['CPD']+res['zIRM']
    res['ResidNorm']=res['CAID']/np.maximum(m('KL'),1e-7)**.5
    return res
