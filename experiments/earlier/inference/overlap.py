from pathlib import Path
import json,collections,csv
from tokenizers import Tokenizer
tok=Tokenizer.from_file('../smol360/tokenizer.json');tok.enable_truncation(max_length=128)
def grams(t):
 t=' '.join(t.split()).removeprefix('Given a document to generate the summary of the document. Article: ')
 x=tok.encode(t,add_special_tokens=False).ids
 return set(zip(x,x[1:],x[2:],x[3:],x[4:]))
def load(p):
 return [json.loads(s) for s in Path(p).read_bytes().splitlines() if s]
docs=load('docs.jsonl')
meta=list(csv.DictReader(open('split.csv')))
sets=[grams(x['text'])for x in docs]
db=collections.defaultdict(list)
for i,g in enumerate(sets):
 for t in g:db[t].append(i)
for tag in ['prior','cal','test']:
 peak=0;cnt=0;near=0
 def consider(g,i):
  global peak,cnt,near
  c=collections.Counter(k for t in g for k in db.get(t,[]) if meta[k]['split']=='test' and (i<0 or k>i))
  val=max([v/(len(g)+len(sets[k])-v)for k,v in c.items()]+[0])
  peak=max(peak,val);near+=val>=.8;cnt+=1
 if tag=='prior':
  for f in ['3/private/dx','4/private/dx','22/private/dx22','23/private/core','23/private/news','23/private/cleannews','23/private/dom24','25/private/origin','25/private/outside']:
   for r in load('../caid'+f+'.jsonl'):consider(grams(r['text']),-1)
 else:
  for i,r in enumerate(meta):
   if r['split']==tag:consider(sets[i],i if tag=='test' else -1)
 print(tag,cnt,peak,near,flush=True)
