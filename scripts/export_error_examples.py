"""Join saved dev errors to official labeled dev text only for post-hoc analysis."""
import argparse,csv
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--dev',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
with a.dev.open(encoding='utf-8',newline='') as f: data=list(csv.DictReader(f))
assert len(data)==660 and len({r['instance_id'] for r in data})==660
d={r['instance_id']:r for r in data}
with (R/'results/final_inference/error_instances.csv').open(newline='') as f: errors=list(csv.DictReader(f))
with a.out.open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['instance_id','text1','text2','gold','prediction']);w.writeheader()
 for e in errors:
  x=d[e['instance_id']];assert x['label']==e['gold']
  w.writerow({**e,'text1':x['text1'],'text2':x['text2']})
print('Wrote',len(errors),'errors for qualitative review of DEVELOPMENT data only.')
