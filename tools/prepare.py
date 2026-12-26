"""Restore only the expected local files. Never fetch or unpack arbitrary archive paths."""
import argparse,hashlib,os,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def restore(mode,archive):
    if mode=='models':
        src=root/'detector'
        files={f:h for h,f in (s.split('  ',1)for s in (src/'SHA256SUMS').read_text().splitlines())if f.startswith('models/')}
    else:
        src=root/'experiments'
        targets=['manifest.csv','reference.csv','matched.csv']
        for tag in ('360','1700','7000'):
            targets.extend(['scores'+tag+'.csv','terms'+tag+'.npz'])
        files={'results/'+n:None for n in targets}
        for key in ['source','heldout','development/passages','development/panels']:
            files['earlier/'+key+'.csv']=None
    with zipfile.ZipFile(archive) as z:
        if mode=='evidence':
            sums={f:h for h,f in (s.split('  ',1)for s in z.read('SHA256SUMS.txt').decode().splitlines())}
            files={k:sums[k] for k in files}
        for key,h in files.items():
            dest=src/key
            if dest.exists():
                with dest.open('rb') as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()==h:continue
                raise FileExistsError(f'Unexpected contents in {key}')
            dest.parent.mkdir(exist_ok=True,parents=True)
            tmp=dest.with_suffix(dest.suffix+'.partial')
            digest=hashlib.sha256()
            with tmp.open('xb')as out,z.open(key)as f:
                for chunk in iter(lambda:f.read(2**20),b''):
                    out.write(chunk);digest.update(chunk)
            if digest.hexdigest()!=h:
                tmp.unlink()
                raise ValueError('Checksum mismatch in '+key)
            tmp.rename(dest)
    print(f'Checked {len(files)} local {mode} files.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('models','evidence'))
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    restore(args.mode,args.archive)
