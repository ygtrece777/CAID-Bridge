"""Falcon-7B in BF16. Keep one decoder block on device at a time."""
from hidden45 import *
from safetensors import safe_open
from transformers.models.falcon.modeling_falcon import FalconConfig,FalconDecoderLayer,FalconRotaryEmbedding
import math
def tensor_loader(d):
 files=json.loads((d/'model.safetensors.index.json').read_text())['weight_map']
 def param(k):
  with safe_open(str(d/files[k]),framework='pt',device='cpu')as f:
   a=f.get_tensor(k)
   assert a.dtype==torch.bfloat16
   return a
 return param
@torch.inference_mode()
def encode(j,task,span=None):
 key='7000'
 d=Path(dirs[key][j]); dest=name(key,j)
 assert (d/'verified.txt').exists()
 assert sha(d/'tokenizer.json')==sha(Path(dirs[key][0])/'tokenizer.json')
 cfg=FalconConfig.from_pretrained(d,local_files_only=True)
 cfg._attn_implementation='eager' if task=='tcd' else 'sdpa'
 assert not cfg.alibi and cfg.multi_query and not cfg.new_decoder_architecture
 X=inputs(key)['x']
 if span is not None:X=X[slice(*span)]
 tok=Tokenizer.from_file(str(d/'tokenizer.json'))
 n=len(X);dev='cuda';dim=cfg.hidden_size
 get=tensor_loader(d)
 start=sync()
 torch.cuda.reset_peak_memory_stats()
 word=get('transformer.word_embeddings.weight').cuda()
 x=torch.tensor(X,device=dev)
 unique,inv=np.unique(X[:,1:-1],return_inverse=True)
 local=word[torch.tensor(unique,device=dev)][:,None]
 print('Falcon',task,j,n,'unique',len(unique),flush=True)
 if task=='halo':
  # Stream banks in manageable length-sorted groups. A common left pad aligns final targets.
  pairs=make_halo(tok,X)
  seq=[q[ms]for q in pairs for ms in (0,1)]
  order=np.argsort(list(map(len,seq)))
  batches=[]
  for i in range(0,len(order),80):
   items=[seq[y] for y in order[i:i+80]]
   l=max(map(len,items));k=torch.tensor([l-len(r)for r in items],device=dev)
   y=torch.tensor([[0]*(l-len(r))+r for r in items],device=dev)
   batches.append((word[y],k))
 else:
  h=word[x]
 del word,x
 rope=FalconRotaryEmbedding(cfg,device=dev)
 def step(block,z,kk=None):
  length=z.shape[1]
  ii=torch.arange(length,device=dev)
  pos=ii[None]
  mask=None
  if kk is not None:
   pos=(pos-kk[:,None]).clamp_min(0)
   valid=(ii[None,None,:]>=kk[:,None,None])&(ii[None,None,:]<=ii[None,:,None])
   mask=torch.zeros_like(valid,dtype=z.dtype).masked_fill_(~valid,torch.finfo(z.dtype).min)[:,None]
  if task=='tcd':mask=torch.full((1,1,length,length),torch.finfo(z.dtype).min,device=dev,dtype=z.dtype).triu(1)
  return block(z,alibi=None,attention_mask=mask,position_ids=pos,cache_position=ii,position_embeddings=rope(z,pos),output_attentions=task=='tcd')
 all_ent=[]
 for l in range(cfg.num_hidden_layers):
  with torch.device('meta'):block=FalconDecoderLayer(cfg,l)
  block.load_state_dict({k:get('transformer.h.'+str(l)+'.'+k) for k in block.state_dict()},strict=True,assign=True)
  block=block.cuda().eval()
  if task=='halo':
   for z,kk in batches:
    z.copy_(step(block,z.to(dev),kk)[0])
  else:
   entropy=[]
   batch=32 if task=='tcd' else 96
   for i in range(0,n,batch):
    w=h[i:i+batch]
    arr,att=step(block,w)
    w.copy_(arr)
    if task=='tcd':
     p=att.float()
     entropy.append(-(p*p.clamp_min(1e-30).log()).sum(-1).mean(1))
     del p,att
   if task=='tcd':
    all_ent.append(torch.cat(entropy))
   else:
    for chunk in local.split(8192):chunk.copy_(step(block,chunk)[0])
  del block
  if l%2==0:print(j,task,l,round(sync()-start,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
 if task=='tcd':
  en=torch.stack(all_ent,1)
  select=en.mean(-1)<en.mean((1,2))[:,None]
  select[:,:en.size(1)//2]=False
  e=(en*select[:,:,None]).sum(1)/select.sum(1,keepdim=True).clamp_min(1)
  np.savez(dest+'extra.npz',tw=(-e[:,2:]/.7).softmax(-1).cpu().numpy())
  return
 weight,bias=[get('transformer.ln_f.'+s).cuda()for s in ('weight','bias')]
 def ln(z):return torch.nn.functional.layer_norm(z,(dim,),weight,bias,cfg.layer_norm_epsilon)
 if task=='halo':
  head=get('lm_head.weight').cuda()
  vals=torch.empty(n*2,126,dim,dtype=torch.bfloat16)
  for i,(z,kk) in enumerate(batches):vals[order[80*i:80*i+len(z)]]=ln(z[:,1-128:-1].to(dev)).cpu()
  ce=[]
  for chunk in vals.split(8):
   a,b=torch.nn.functional.linear(chunk.cuda(),head).float().log_softmax(-1).reshape(-1,2,126,cfg.vocab_size).unbind(1)
   ce.append((-(a.exp()*b).sum(-1).mean(-1)).cpu().numpy())
  np.save(dest+'bank'+str(span[0])+'.npy',np.concatenate(ce))
  return
 for chunk in h.split(80):chunk.copy_(ln(chunk))
 local=ln(local)
 t=sync()-start
 cost=dict(full=t,local=0,peak=torch.cuda.max_memory_allocated()/2**20,unique=len(unique),parameters=14434379520//2)
 np.save(dest+'.npy',h.cpu().view(torch.int16).numpy())
 np.savez(dest+'local.npz',hidden=local[:,0].cpu().view(torch.int16).numpy(),ix=inv.reshape(n,126))
 save_file({'head':get('lm_head.weight').contiguous()},dest+'.safetensors')
 Path(dest+'.json').write_text(json.dumps(cost))
 print('finished',cost,flush=True)
if __name__=='__main__':
 for task in sys.argv[1:]:
  if task=='halo':
   ids=range(0,len(inputs('7000')['x']),320)
   dest=name('7000',0)
   for i in ids:
    if not Path(dest+'bank'+str(i)+'.npy').exists():
     encode(0,task,(i,i+320))
     gc.collect();torch.cuda.empty_cache()
   aux=dict(np.load(dest+'extra.npz'))
   np.savez(dest+'extra.npz',tw=aux['tw'],ce=np.concatenate([np.load(dest+'bank'+str(i)+'.npy') for i in ids]))
  else:encode(int(task=='inst'),task)
  gc.collect();torch.cuda.empty_cache()
