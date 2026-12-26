"""Staged observer passes. Run from the scale experiment root. No source labels enter inference."""
import os,sys,time,json,gc
os.environ['OPENBLAS_NUM_THREADS']='1'
from score import *
from transformers import AutoModelForCausalLM
from safetensors.torch import save_file
from collections import Counter,defaultdict
root=Path(os.environ.get('CAID_MODELS','models'))
dirs={'360':['../detector/models/base','../detector/models/instruct'],
      '1700':[str(root/'SmolLM2-1.7B'),str(root/'SmolLM2-1.7B-Instruct')],
      '7000':[str(root/'falcon-7b'),str(root/'falcon-7b-instruct')]}
def sync():
 torch.cuda.synchronize()
 return time.perf_counter()
def name(key,j):return 'private/'+key+'_'+str(j)
def inputs(key):
 return np.load('private/'+('falcon' if key=='7000' else 'smol')+'.npz')
def make_halo(tok,X):
 human,machine=json.loads(Path('../caid23/private/retrieved360.json').read_text())
 assert len(human)==len(machine)==187
 q=Tokenizer.from_file('../smol360/tokenizer.json')
 encode=lambda t:tok.encode(t,add_special_tokens=False).ids
 if len(tok.get_vocab())!=len(q.get_vocab()):
  human,machine=([encode(q.decode(l,skip_special_tokens=False))[:64] for l in pool] for pool in [human,machine])
 index=defaultdict(list)
 avg=np.mean(list(map(len,human)))
 for i,r in enumerate(human):
  for k,f in Counter(r).items():index[k].append((i,f*2.2/(f+1.2*(.25+.75*len(r)/avg))))
 def retrieve(x):
  z=np.zeros(len(human))
  for k in set(x):
   v=index[k];idf=np.log((len(z)+1)/(len(v)+.5))
   for i,u in v:z[i]+=idf*u
  return np.argsort(-z,kind='stable')[:3]
 def prefix(ids,ms):
  who='model-generated' if ms else 'human-written'
  s=encode(f'I am providing you with 3 {who} passages that are relevant to the input text.\n{who.capitalize()} passages:\n')
  for j,i in enumerate(ids):s+=encode(f'[{j+1}] ')+(machine if ms else human)[i]+encode('\n')
  return s+encode('Input text:\n')
 return [[prefix(retrieve(r),ms)+r for ms in (False,True)]for r in X.tolist()]
@torch.inference_mode()
def run(key,j):
 d=Path(dirs[key][j])
 assert sha(d/'tokenizer.json')==sha(Path(dirs['360'][0] if key!='7000' else dirs[key][0])/'tokenizer.json')
 tok=Tokenizer.from_file(str(d/'tokenizer.json'))
 X=inputs(key)['x']
 n=len(X)
 dest=name(key,j)
 B=AutoModelForCausalLM.from_pretrained(d,dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa',trust_remote_code=False).eval().cuda()
 print(key,j,'loaded',B.num_parameters(),flush=True)
 save_file({'head':B.lm_head.weight.cpu().contiguous()},dest+'.safetensors')
 x=torch.tensor(X,device='cuda')
 sz=B.config.hidden_size
 full=np.lib.format.open_memmap(dest+'.npy','w+',dtype=np.int16,shape=(n,128,sz))
 unique,inv=np.unique(X[:,1:-1],return_inverse=True)
 local=[]
 torch.cuda.reset_peak_memory_stats()
 start=sync()
 for i in range(0,n,16):
  h=B.model(x[i:i+16],use_cache=False).last_hidden_state
  full[i:i+16]=h.cpu().view(torch.int16).numpy()
 full.flush()
 t1=sync()
 for i in range(0,len(unique),512):
  batch=torch.tensor(unique[i:i+512,None],device='cuda')
  local.append(B.model(batch,use_cache=False).last_hidden_state[:,0].cpu().view(torch.int16).numpy())
 t2=sync()
 np.savez(dest+'local.npz',hidden=np.concatenate(local),ix=inv.reshape(n,126))
 cost=dict(full=t1-start,local=t2-t1,peak=torch.cuda.max_memory_allocated()/2**20,unique=len(unique),parameters=B.num_parameters())
 print('encoded',cost,flush=True)
 Path(dest+'.json').write_text(json.dumps(cost))
 if j==0 and key=='optional':
  B.set_attn_implementation('eager')
  eL=[]
  for i in range(0,n,6):
   weights=B.model(x[i:i+6],use_cache=False,output_attentions=True).attentions
   assert weights[0] is not None
   w=torch.stack(weights,1).float()
   en=-(w*w.clamp_min(1e-30).log()).sum(-1).mean(2)
   select=en.mean(-1)<en.mean((1,2))[:,None]
   select[:,:en.size(1)//2]=False
   e=(en*select[:,:,None]).sum(1)/select.sum(1,keepdim=True).clamp_min(1)
   eL.append((-e[:,2:]/.7).softmax(-1).cpu().numpy())
   del w,weights
  B.set_attn_implementation('sdpa')
  print('TCD',sync()-t2,flush=True)
  halo=make_halo(tok,X)
  ce=[]
  for i in range(0,n,4):
   seq=[q[ms] for ms in (0,1) for q in halo[i:i+4]]
   l=max(map(len,seq))
   t=torch.tensor([[0]*(l-len(r))+r for r in seq],device='cuda')
   mask=torch.tensor([[0]*(l-len(r))+[1]*len(r) for r in seq],device='cuda')
   h=B.model(t,attention_mask=mask,use_cache=False).last_hidden_state[:,1-128:-1]
   a,b=B.lm_head(h).float().log_softmax(-1).chunk(2)
   ce.append((-(a.exp()*b).sum(-1).mean(-1)).cpu().numpy())
   del a,b
   if i%400==0:print('bank',i,sync()-t2,flush=True)
  np.savez(dest+'extra.npz',tw=np.concatenate(eL),ce=np.concatenate(ce))
 print('finished',key,j,sync()-start,flush=True)
if __name__=='__main__':
 for j in map(int,sys.argv[2:]):
  run(sys.argv[1],j);gc.collect();torch.cuda.empty_cache()
