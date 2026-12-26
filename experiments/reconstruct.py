"""From the DX release, recover selected strings and encode just the public manifest."""
from pathlib import Path
import sys,csv,json,mmap,hashlib,re
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,'code')
from boundaries import lookup,properties
dx,smol,falcon,target=map(Path,sys.argv[1:])
target.mkdir(exist_ok=True)
m=list(csv.DictReader(open('results/manifest.csv')))
def key(r):return (r['domain'],r['model'],r['label'],r['digest'])
need={key(r) for r in m}
found={}
with dx.open('rb')as fp:
 z=mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ)
 for x in re.finditer(br'\{[^\n]*?"split": "(train|test)", "domain": "[^"]+"\}',z):
  if x[1]!=b'train' or b'"lang": "english"' not in x[0]:continue
  r=json.loads(x[0])
  if r['model']not in ['gemini-2.5-flash','qwen-max']:continue
  for j,k in enumerate(['human_written_text','llm_generated_text']):
   s=' '.join(r[k].split()).removeprefix('Given a document to generate the summary of the document. Article: ')
   h=(r['domain'],r['model'],str(j),hashlib.sha256(s.encode()).hexdigest())
   if h in need:found[h]=s
assert len(found)==len(need)==len(m)==768
texts=[found[key(r)]for r in m]
for name,d in [('smol',smol),('falcon',falcon)]:
 tok=Tokenizer.from_file(str(d/'tokenizer.json'));tok.enable_truncation(128)
 if name=='smol':tab=lookup(tok)
 X=[];S=[]
 for s in texts:
  e=tok.encode(s,add_special_tokens=False);assert len(e.ids)==128
  X.append(e.ids)
  if name=='smol':a=properties(e.ids,tab)[:,3]
  else:
   end=0;a=[]
   for lo,hi in e.offsets:
    a.append(max(0,hi-max(lo,end)));end=max(end,hi)
  S.append(a)
 np.savez(target/(name+'.npz'),x=X,starts=S,idx=np.arange(len(m)))
(target/'text.json').write_text(json.dumps(texts))
print('Recovered',len(texts),'documents and both tokenizations.')
