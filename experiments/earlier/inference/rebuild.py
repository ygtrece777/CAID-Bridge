"""Recover the evaluated texts from original releases, skipping the historical screening step."""
import sys,json,csv,mmap,re,hashlib
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from boundaries import lookup,properties
m4,dx,model,target=map(Path,sys.argv[1:])
target.mkdir(exist_ok=True)
tok=Tokenizer.from_file(str(model/'tokenizer.json'));tok.enable_truncation(max_length=128);table=lookup(tok)
rows=list(csv.DictReader((Path(__file__).resolve().parent/'split.csv').open()))
need={r['id'] for r in rows}
texts={}
def add(d,s):
 s=' '.join(s.split()).removeprefix('Given a document to generate the summary of the document. Article: ')
 uid=hashlib.sha256((d+'|'+s).encode()).hexdigest()[:24]
 if uid in need:texts[uid]=s
for line in m4.read_bytes().splitlines():
 if not line.strip():continue
 r=json.loads(line)
 for k in ['human_text','machine_text']:add('M4',r[k])
with dx.open('rb') as fp:
 z=mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ)
 for x in re.finditer(br'\{[^\n]*?"split": "(train|test)", "domain": "[^"]+"\}',z):
  if x[1]!=b'train' or b'"lang": "english", "model": "deepseek-v3"' not in x[0]:continue
  r=json.loads(x[0])
  for k in ['human_written_text','llm_generated_text']:add(r['domain'],r[k])
assert set(texts)==need
starts=[]
with (target/'docs.jsonl').open('w',encoding='utf8') as f:
 for r in rows:
  uid=r['id'];t=texts[uid]
  x=tok.encode(t,add_special_tokens=False).ids
  assert len(x)==128
  starts.append(properties(x,table)[:,3]);print(json.dumps(dict(id=uid,text=t)),file=f)
np.save(target/'starts.npy',starts)
print(len(texts),'recovered')
