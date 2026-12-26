from pathlib import Path
import hashlib
base=Path(__file__).resolve().parent
def digest(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def verify():
 p=base/'SHA256SUMS'
 for line in p.read_text('utf8').splitlines():
  d,n=line.split('  ',1)
  if digest(base/n)!=d:raise ValueError('Mismatch: '+n)
 return digest(p)
if __name__=='__main__':print('Manifest SHA256',verify())
