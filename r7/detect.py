"""Score local UTF-8 JSONL with the frozen SmolLM2-360M pair."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from rule import combine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "detector"))
from score import models, evaluate, torch
from refine import refine
from exponent35 import score_adaptive
from boundaries import properties, lookup

def pad(tensor, size):
    return torch.cat([tensor, tensor[-1:].expand(size-len(tensor), *tensor.shape[1:])])

def read_inputs(path, tokenizer):
    rows, seen = [], set()
    tokenizer.enable_truncation(128)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        identifier, text = record["id"], record["text"]
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen or not isinstance(text, str):
            raise ValueError("Each row needs a unique string id and a text string")
        text = " ".join(text.split()).removeprefix("Given a document to generate the summary of the document. Article: ")
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) != 128:
            raise ValueError(f"Fewer than 128 tokens for {identifier!r}")
        seen.add(identifier)
        rows.append((identifier, ids))
    if not rows:
        raise ValueError("Empty input")
    return rows

def hidden_states(model, sequence):
    full = model.model(pad(sequence,16),use_cache=False).last_hidden_state[:len(sequence)]
    unique, inverse = torch.unique(sequence[:,1:-1], return_inverse=True)
    parts = [model.model(pad(chunk[:,None],512),use_cache=False).last_hidden_state[:len(chunk),0]
             for chunk in unique.split(512)]
    return full, torch.cat(parts)[inverse]

def predictions(model, sequence, repeat=False):
    full, local = hidden_states(model, sequence)
    def logits(h):
        return model.lm_head(pad(h,6).flatten(0,1)).float().log_softmax(-1)
    full_probs = logits(full[:,1:]).reshape(6,127,-1)[:len(sequence)]
    targets = sequence[:,2:]
    repetition = -full_probs[:,1:].gather(2, targets[:,:,None]).squeeze(2) if repeat else None
    local_probs = logits(local).reshape(6,126,-1)[:len(sequence)]
    return full_probs[:,:-1].flatten(0,1), local_probs.flatten(0,1), repetition

@torch.inference_mode()
def score_batch(rows, base, instruct, byte_map):
    ids = torch.tensor([tokens for _,tokens in rows],device="cuda")
    starts = np.stack([properties(tokens,byte_map)[2:,3] for _,tokens in rows])
    a,b,repeat = predictions(base,ids,repeat=True)
    c,d,_ = predictions(instruct,ids)
    targets = ids[:,2:].flatten()
    terms = evaluate(a,b,c,d,targets,9)
    bad = (terms["err"]>1e-4) | (terms["jensen"].abs()>1e-4) | ~terms["err"].isfinite()
    for j in bad.nonzero().flatten().tolist():
        values,_,_ = refine(a[j],b[j],c[j],d[j],int(targets[j]))
        for key in values.keys() & terms.keys():
            terms[key][j] = float(values[key])
    arrays = {k:v.cpu().numpy().astype(float).reshape(len(rows),126) for k,v in terms.items()}
    arrays["Telescope"] = repeat.cpu().numpy()
    return combine(arrays,score_adaptive(arrays,starts)[0])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    for name in ("base","instruct"):
        p.add_argument("--"+name,type=Path,default=ROOT/"detector"/"models"/name)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output path")
    tokenizer,base,instruct = models(args.base,args.instruct)
    rows = read_inputs(args.input,tokenizer)
    byte_map = lookup(tokenizer)
    results = []
    for i in range(0,len(rows),6):
        batch = rows[i:i+6]
        scores = score_batch(batch,base,instruct,byte_map)
        for j,(identifier,_) in enumerate(batch):
            results.append(dict(id=identifier, **{k:float(v[j]) for k,v in scores.items()}))
    with args.output.open("x",encoding="utf8") as stream:
        for result in results:
            stream.write(json.dumps(result,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
