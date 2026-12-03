from pathlib import Path
import csv,hashlib,sys
root=Path(__file__).resolve().parents[1]
missing=[];bad=[];ok=0
for r in csv.DictReader((root/'docs/source_manifest.csv').open()):
 p=root/r['module']/r['path']
 if not p.exists():
  if r['location']=='controlled': missing.append(str(p.relative_to(root)))
  else: bad.append(str(p.relative_to(root))+' missing')
 elif hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:bad.append(str(p.relative_to(root))+' hash mismatch')
 else:ok+=1
print(f'Verified {ok}; controlled files absent {len(missing)}; errors {len(bad)}')
for x in bad:print(x)
sys.exit(bool(bad))
