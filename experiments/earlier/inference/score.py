"""Evaluate paired observers without labels. Run from the project directory."""
import os, time, json, hashlib, argparse
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
torch.set_num_threads(2)
torch.set_float32_matmul_precision('highest')
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def models(base,inst):
    assert sha(base/'tokenizer.json')==sha(inst/'tokenizer.json')
    print('tokenizer',sha(base/'tokenizer.json'),flush=True)
    def load(d):
        print(d.name,sha(d/'model.safetensors'),flush=True)
        return LlamaForCausalLM.from_pretrained(d,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    return Tokenizer.from_file(str(base/'tokenizer.json')),load(base),load(inst)
def observer(m,x,t,k,rep=False):
    # Columns t are target offsets, zero based. No target is present in its context.
    pred=m.model(x,use_cache=False).last_hidden_state
    a=m.lm_head(pred[:,t-1]).flatten(0,1).float().log_softmax(-1)
    w=x.unfold(1,k,1)[:,t-k,:].reshape(-1,k)
    b=m(w,logits_to_keep=1,use_cache=False).logits[:,0].float().log_softmax(-1)
    if rep:
        l=m.lm_head(pred[:,t]).float()
        return a,b,-l.log_softmax(-1).gather(2,x[:,t,None]).flatten()
    return a,b
def projection(a,b,c,d,steps=8):
    # a=base full, b=base local, c=instruct full, d=instruct local
    P=c.exp()
    F=torch.stack([b,a-b,d-b],1)
    m=(F@P.unsqueeze(2))
    F=F-m
    theta=torch.ones((len(a),3,1),device=a.device,dtype=a.dtype)
    def score(u):
        return (u.transpose(1,2)@F).squeeze(1).log_softmax(-1)
    q=score(theta)
    q0=q
    eye=torch.eye(3,device=a.device,dtype=a.dtype)[None]
    loss=(P*(c-q)).sum(-1)
    for j,init in [(2,a),(1,d)]:
        other=(P*(c-init)).sum(-1)
        mask=other<loss
        w=torch.ones_like(theta)
        w[:,j]=0
        theta=torch.where(mask[:,None,None],w,theta)
        q=torch.where(mask[:,None],init,q)
        loss=torch.minimum(other,loss)
    # Damped Newton. Shrink the next proposal independently for rejected rows.
    eta=torch.ones_like(loss)
    for _ in range(steps):
        v=q.exp()
        g=F@(v-P).unsqueeze(-1)
        h=(F*v[:,None])@F.transpose(1,2)-g@g.transpose(1,2)
        h=h+1e-6*eye
        move=torch.linalg.solve_ex(h,g)[0]
        nxt=theta-move*eta[:,None,None]
        u=score(nxt)
        val=(P*(c-u)).sum(-1)
        ok=val<=loss+2e-6
        theta=torch.where(ok[:,None,None],nxt,theta)
        loss=torch.where(ok,val,loss)
        eta=torch.where(ok,(eta*1.5).clamp_max(1),eta*.5)
        q=torch.where(ok[:,None],u,q)
    residual=(F@(q.exp()-P).unsqueeze(-1)).abs().amax(dim=(1,2))
    if a.dtype==torch.float32:
        bad=residual>1e-4
        if bad.any():
            _,u,err,coeff=projection(*[x[bad].double() for x in (a,b,c,d)],steps=35)
            q[bad]=u.float()
            residual[bad]=err.float()
            theta[bad]=coeff.float().unsqueeze(-1)
    return q0,q,residual,theta.squeeze(-1)
@torch.inference_mode()
def evaluate(a,b,c,d,y,steps=8):
    def obs(z):return z.gather(1,y[:,None]).view(-1)
    def exp(p,w):return (p*w).sum(-1)
    P=c.exp();B=a.exp()
    v={}
    def moments(key,p,w):
        u=exp(p,w)
        v[key]=obs(w)-u
        v[key+'Var']=exp(p,(w-u[:,None]).square())
    v['LL']=obs(a)
    v['LLi']=obs(c)
    v['Entropy']=exp(B,a)
    v['LogRank']=-((a>obs(a)[:,None]).sum(-1)+1).float().log()
    v['Cross']=-exp(B,c)
    v['IRM']=obs(c)-obs(a)
    v['LocalIRM']=obs(d)-obs(b)
    v['Diff']=v['IRM']-v['LocalIRM']
    moments('Fast',B,a);moments('FastI',P,c)
    moments('CPD',B,a-b);moments('CPDi',P,c-d)
    moments('LAPD',B,-c*(c-a))
    moments('zIRM',B,c-a)
    delta=(a/.7).log_softmax(-1)-(a/1.4).log_softmax(-1)
    v['ts']=obs(delta);v['tm']=exp(B,delta)
    v['tv']=exp(B,delta.square())
    q0,q,g,theta=projection(a,b,c,d,steps)
    v['Q0']=obs(c-q0);v['CAID']=obs(c-q);v['Main']=obs(q-a)
    v['KL']=exp(P,c-q); v['KL0']=exp(P,c-q0)
    v['totalKL']=exp(P,c-a);v['fitKL']=exp(q.exp(),q-a)
    v['err']=g
    v['jensen']=v['totalKL']-v['KL']-v['fitKL']
    moments('zCAID',q.exp(),c-q)
    moments('zMain',B,q-a)
    moments('Familiar',B,q)
    moments('Direct',B,c)
    moments('NoShift',B,c-q)
    moments('LocalNull',q.exp(),q)
    moments('Reverse',P,c-q)
    # Midranks under each conditional reference, with ties sharing mass.
    for key,reference,quantity in [('RankQ',B,q),('RankR',q.exp(),c-q),('RankI',B,c)]:
        cut=obs(quantity)[:,None]
        v[key]=exp(reference,(quantity<cut).float()+.5*(quantity==cut))-.5
    v['Qcross']=-exp(B,q)
    v['Qlog']=obs(q)
    v['cov']=exp(B,(q-exp(B,q)[:,None])*((c-q)-exp(B,c-q)[:,None]))
    for j in range(3):v['theta'+str(j+1)]=theta[:,j]
    return v
def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]
@torch.inference_mode()
def run(args):
    tok,base,inst=models(args.base,args.instruct)
    if args.file:
        docs=read(args.file)
        ids=[d['id'] for d in docs]
        assert len(set(ids))==len(ids)
        T=[tok.encode(d['text'],add_special_tokens=False).ids[:args.length] for d in docs]
        assert min(map(len,T))>=min(64,args.length)
        lens=np.array(list(map(len,T)))
        mat=np.array([a+[0]*(args.length-len(a)) for a in T])
    else:
        ids=list(map(str,range(64)));lens=np.repeat(args.length,len(ids))
        mat=np.random.default_rng(13).integers(50,45000,(len(ids),args.length))
    x=torch.tensor(mat,device='cuda')
    t=torch.arange(args.start,args.length,args.stride,device='cuda')
    assert args.k<=args.start
    value=[];timings=[]
    for i in range(0,len(mat),args.batch):
        if i==args.batch:torch.cuda.reset_peak_memory_stats()
        w=x[i:i+args.batch]
        torch.cuda.synchronize();t0=time.perf_counter()
        a,b,tel=observer(base,w,t,args.k,True);c,d=observer(inst,w,t,args.k)
        torch.cuda.synchronize();t1=time.perf_counter()
        out=evaluate(a,b,c,d,w[:,t].flatten(),args.steps)
        out['Telescope']=tel
        del a,b,c,d
        value.append(torch.stack(list(out.values()),1).view(len(w),len(t),-1).cpu().numpy())
        timings.append([len(w),t1-t0,time.perf_counter()-t1])
        if i==0 or i//args.batch%25==0 or i+args.batch>=len(mat):
            print(i,len(mat), 's',np.round(np.sum(timings,0),2),'peak MB',int(torch.cuda.max_memory_allocated()/1e6),'err',float(out['err'].max()),flush=True)
    z=np.concatenate(value)
    assert np.isfinite(z).all()
    np.savez_compressed(args.save,ids=ids,lengths=lens,t=t.cpu().numpy(),timing=timings,peak=torch.cuda.max_memory_allocated(),**dict(zip(out,z.transpose(2,0,1))))
    for k in ['err','jensen','KL','CAID']:
        print(k,np.quantile(np.abs(z[:,:,list(out).index(k)]),[.5,.95,.99,.999,1]))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,x in [('file',None),('base','../smol'),('instruct','../peers/instruct'),('save','private/check.npz')]:
        p.add_argument('--'+k,type=Path,default=x)
    for k,x in dict(start=16,k=8,stride=2,batch=12,length=128,steps=9).items():p.add_argument('--'+k,type=int,default=x)
    run(p.parse_args())

