from pathlib import Path
from tokenizers import Tokenizer
import numpy as np, re,hashlib,mmap,json,collections,csv
from boundaries import lookup,properties
tok=Tokenizer.from_file('../smol360/tokenizer.json')
tok.enable_truncation(max_length=128)
tbl=lookup(tok)
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def norm(t):return ' '.join(t.split()).removeprefix('Given a document to generate the summary of the document. Article: ')
def seq(t):return tok.encode(norm(t),add_special_tokens=False).ids
def key(x):return tuple(x[:16])
def read(p):return [json.loads(x) for x in Path(p).read_bytes().splitlines() if x]
seen=set();prev=set()
for tag in ['3/private/dx','4/private/dx','22/private/dx22','23/private/core','23/private/news','23/private/cleannews','23/private/dom24','25/private/origin','25/private/outside']:
 for r in read('../caid'+tag+'.jsonl'):
  seen.add(key(seq(r['text'])))
  prev.add(r['group'])
print('prior',len(seen),flush=True)
pool=collections.defaultdict(list)
for r in read('../caid25/private/arxiv_chatGPT.jsonl'):
 if h(r['prompt'])[:24] not in prev:pool['M4'].append((r['prompt'],r['human_text'],r['machine_text']))
with open('../caid23/private/dx256.json','rb') as fp:
 z=mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ)
 for x in re.finditer(br'\{[^\n]*?"split": "(train|test)", "domain": "[^"]+"\}',z):
  if x[1]!=b'train' or b'"lang": "english", "model": "deepseek-v3"' not in x[0]: continue
  r=json.loads(x[0])
  if r['domain'] in ['News','Novel','Wiki']:
   pool[r['domain']].append((norm(r['human_written_text']),r['human_written_text'],r['llm_generated_text']))
docs=[];starts=[];meta=[]
for d,rows in pool.items():
 sel=[];used=set();counter=collections.Counter()
 for g,a,b in sorted(rows,key=lambda r:h('caid-r4|'+r[0])):
  xx=[seq(a),seq(b)];u=set(map(key,xx))
  if min(map(len,xx))<128:counter['short']+=1;continue
  if len(u)!=2 or u&seen or g in used:counter['repeat']+=1;continue
  seen.update(u);used.add(g);sel.append((g,a,b,xx))
 nc=199 if len(sel)>=299 else 99
 nt=min(150,len(sel)-nc)
 print(d,len(rows),len(sel),counter,nc,nt,flush=True)
 if nt<45:continue
 for i,(g,a,b,xx) in enumerate(sel[:nc+nt]):
  for j,t in enumerate((a,b)):
   if j and i<nc: continue
   uid=h(d+'|'+norm(t))[:24]
   docs.append(dict(id=uid,text=norm(t)))
   starts.append(properties(xx[j],tbl)[:,3])
   meta.append(dict(id=uid,panel=d,split='cal' if i<nc else 'test',pair=i,label=j))
Path('docs.jsonl').write_text(''.join(json.dumps(d)+'\n' for d in docs),encoding='utf8')
np.save('starts.npy',starts)
with open('split.csv','w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(meta[0]));w.writeheader();w.writerows(meta)
print(len(docs),h(Path('split.csv').read_text()),flush=True)
