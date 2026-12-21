"""Verify deployed ensemble labels against prior saved development predictions (no label input)."""
import csv,argparse,os,httpx
p=argparse.ArgumentParser()
p.add_argument("--dev",required=True);p.add_argument("--expected",required=True)
p.add_argument("--host",default="http://127.0.0.1:8000");p.add_argument("--limit",type=int,default=0)
a=p.parse_args()
with open(a.expected,encoding="utf-8-sig") as f: expected={r['instance_id']:r['label'] for r in csv.DictReader(f)}
with open(a.dev,encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
rows=rows[:a.limit] if a.limit else rows
m=[]
with httpx.Client(timeout=60) as c:
    for row in rows:
        d=c.post(a.host+"/api/predict",json={"text1":row["text1"],"text2":row["text2"]},headers={"X-Benchmark-Token":os.environ["BENCHMARK_TOKEN"]}).raise_for_status().json()
        if d["served_by"]!="ensemble": raise RuntimeError("Replay must use ensemble")
        if d["label"]!=expected[row["instance_id"]]:m.append(row["instance_id"])
print(f"Replayed {len(rows)} rows: {len(m)} prediction mismatches")
if m: raise SystemExit(1)
