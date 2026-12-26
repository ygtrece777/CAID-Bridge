"""Map GPT byte-level BPE tokens to UTF-8 character boundaries. No labels used."""
import numpy as np
def lookup(tokenizer):
    visible=list(range(33,127))+list(range(161,173))+list(range(174,256))
    special=[i for i in range(256)if i not in visible]
    dec={chr(i):i for i in visible}
    dec.update({chr(256+i):b for i,b in enumerate(special)})
    return [bytes(dec.get(c,32) for c in tokenizer.id_to_token(i)) for i in range(tokenizer.get_vocab_size())]
def properties(ids,table):
    out=[]
    for i in ids:
        x=table[i]
        lead=128<=x[0]<192
        j=len(x)-1
        while j>=0 and 128<=x[j]<192:j-=1
        need=1 if j<0 or x[j]<192 else 2 if x[j]<224 else 3 if x[j]<240 else 4
        trail=(len(x)-j<need) if j>=0 else False
        out.append([lead,trail,len(x),sum(1 for b in x if b<128 or b>=192),int(x.isascii())])
    for j in range(len(out)-1):out[j][1]=out[j+1][0]
    # If the final token consists of continuation bytes, inspect its preceding lead byte.
    if out[-1][0]:
        prefix=b''.join(table[i] for i in ids)
        try:prefix.decode('utf-8');out[-1][1]=False
        except UnicodeDecodeError:out[-1][1]=True
    return np.asarray(out,dtype=np.uint16)
def build(base,extra,tok,tags):
    from pathlib import Path
    import json
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(tok);tbl=lookup(tok)
    data={}
    names=dict(medical='pubmed',dense='docs-normalized',articles='docs-extra-normalized',dense128='long',squad360='squad',med360='pubmed')
    for tag in tags:
        p=(Path('private') if tag in ['transfer2','zhclean'] else extra if tag=='confirm' else base)/(names.get(tag,tag)+'.jsonl')
        z=np.load('results/'+tag+'.npz')
        n=int(z['t'].max())+1;tok.enable_truncation(max_length=n)
        m=[json.loads(s) for s in p.read_bytes().splitlines()]
        assert list(z['ids'])==[r['id']for r in m]
        batch=tok.encode_batch([x['text']for x in m],add_special_tokens=False)
        values=np.stack([properties(b.ids,tbl) for b in batch])
        assert values.shape[1]==n
        data[tag]=values
        print(tag,len(m),flush=True)
    np.savez_compressed('results/boundaries.npz',**data)
if __name__=='__main__':
    from pathlib import Path
    import sys
    build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4:])
