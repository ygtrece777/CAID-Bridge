"""Frozen 360M inference. No labels, fitting, network calls or domain guessing."""
import os,sys,json,hashlib,argparse,csv
from pathlib import Path
base=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
for k in ('HF_HUB_DISABLE_TELEMETRY','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','DO_NOT_TRACK'):os.environ[k]='1'
for k in ('TEMP','TMP','TMPDIR','HF_HOME','HF_HUB_CACHE','HF_XET_CACHE','XDG_CACHE_HOME','TORCH_HOME','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','MPLCONFIGDIR'):
 folder=base/'runtime'/k;folder.mkdir(parents=True,exist_ok=True);os.environ[k]=str(folder)
os.environ['OPENBLAS_NUM_THREADS']='1'
from integrity import verify,digest
def load_file(p):
 seen=set();rows=[]
 with p.open(encoding='utf-8-sig')as f:
  for line in f:
   if not line.strip():continue
   r=json.loads(line)
   if set(r)!={'id','text','domain'} or not all(isinstance(v,str)and v.strip()for v in r.values()):raise ValueError('Expected exactly id, domain, text as strings')
   if r['id'] in seen:raise ValueError('Duplicate id')
   if r['domain']not in ('news','other','unknown'):raise ValueError('Invalid domain')
   seen.add(r['id']);rows.append(r)
 if not rows:raise ValueError('No cases')
 return rows
def main():
 p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('predictions',type=Path)
 a=p.parse_args();rec=Path(str(a.predictions)+'.receipt.json')
 if a.predictions.exists()or rec.exists():raise FileExistsError('Choose new outputs to preserve the first run.')
 manifest=verify()
 before=digest(a.inputs)
 cases=load_file(a.inputs)
 from score import models,observer,evaluate,torch,np
 from refine import refine
 from boundaries import lookup,properties
 from exponent35 import score_adaptive
 import transformers
 if not torch.cuda.is_available()or not torch.cuda.is_bf16_supported():raise RuntimeError('Use a CUDA device with BF16 support.')
 torch.manual_seed(5201)
 tok,b,i=models(base/'models/base',base/'models/instruct')
 tab=lookup(tok);tok.enable_truncation(128)
 X=[tok.encode(' '.join(z['text'].split()).removeprefix('Given a document to generate the summary of the document. Article: '),add_special_tokens=False).ids for z in cases]
 if any(len(x)!=128 for x in X):raise ValueError('Ineligible input. Require 128 tokens for every passage.')
 if len({tuple(x)for x in X})!=len(X):raise ValueError('Duplicate 128-token prefix')
 def padded(x,n):
  return torch.cat([x,x[-1:].expand(n-len(x),*x.shape[1:])],0) if len(x)<n else x
 def states(model,seq):
  f=torch.cat([model.model(padded(w,16),use_cache=False).last_hidden_state[:len(w)] for w in seq.split(16)])
  u,inv=torch.unique(seq[:,1:-1],return_inverse=True)
  l=torch.cat([model.model(padded(w[:,None],512),use_cache=False).last_hidden_state[:len(w),0]for w in u.split(512)])
  return f,l[inv]
 def predict(net,hidden,k):
  f,l=hidden
  def probs(h):return net.lm_head(padded(h[k:k+6],6).flatten(0,1)).float().log_softmax(-1)
  return probs(f[:,1:]).reshape(6,127,-1)[:,:126].flatten(0,1),probs(l)
 rows=[]
 with torch.inference_mode():
  for offset in range(0,len(X),6):
   if offset%48==0:
    w=torch.tensor(X[offset:offset+48],device='cuda')
    h0=states(b,w);h1=states(i,w)
   seq=X[offset:offset+6]
   starts=np.array([properties(x,tab)[2:,3]for x in seq])
   x=padded(torch.tensor(seq,device='cuda'),6)
   a0,a1=predict(b,h0,offset%48);b0,b1=predict(i,h1,offset%48)
   y=x[:,2:].flatten()
   out=evaluate(a0,a1,b0,b1,y,9)
   bad=((out['err']>1e-4)|(out['jensen'].abs()>1e-4)|~out['err'].isfinite()).nonzero().flatten().tolist()
   for j in bad:
    val,_,_=refine(a0[j],a1[j],b0[j],b1[j],int(y[j]))
    for k,v in val.items():
     if k in out:out[k][j]=float(v)
   z={k:v.cpu().numpy().astype(float).reshape(-1,126)[:len(seq)] for k,v in out.items()}
   del a0,a1,b0,b1,out
   S=score_adaptive(z,starts)[0]
   v=z['Familiar']-z['Diff'];D=v[:,32:].mean(1)-v[:,:32].mean(1)
   if not np.isfinite(S+D).all():raise ValueError('Nonfinite score')
   for j,(s,d)in enumerate(zip(S,D)):
    r=cases[offset+j]
    rows.append(dict(id=r['id'],domain=r['domain'],S=float(s),D=float(d),policy=float(d if r['domain']=='news' else s)))
 if digest(a.inputs)!=before:raise ValueError('Input changed')
 with a.predictions.open('x',encoding='utf8')as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=True,allow_nan=False)+'\n')
 rec.write_text(json.dumps(dict(manifest=manifest,inputs=before,predictions=digest(a.predictions),count=len(rows),torch=torch.__version__,transformers=transformers.__version__,device=torch.cuda.get_device_name()),indent=2),encoding='utf8')
 print('Sealed predictions:',len(rows))
if __name__=='__main__':main()
