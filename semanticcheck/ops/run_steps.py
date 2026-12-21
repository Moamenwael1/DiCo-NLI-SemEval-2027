"""Run each load level separately, retain raw Locust artifacts, stop after first failed SLO."""
import argparse, csv, os, subprocess, pathlib
p=argparse.ArgumentParser()
p.add_argument("--host",default="http://127.0.0.1:8000")
p.add_argument("--levels",default="1,2,4,8,16,32")
p.add_argument("--seconds",type=int,default=120)
p.add_argument("--p95-ms",type=float,required=True)
p.add_argument("--output",default="load-results")
a=p.parse_args()
out=pathlib.Path(a.output); out.mkdir(exist_ok=False,parents=True)
results=[]
for n in map(int,a.levels.split(",")):
    prefix=out/f"users_{n}"
    proc=subprocess.run(["locust","-f","locustfile.py","--headless","-H",a.host,"-u",str(n),"-r",str(max(1,min(n,4))),"-t",f"{a.seconds}s","--csv",str(prefix),"--csv-full-history","--html",str(prefix)+".html","--exit-code-on-error","0"],check=False)
    if proc.returncode: raise SystemExit(f"Locust failed at {n}; inspect logs")
    with open(str(prefix)+"_stats.csv",newline="") as f: row=next(r for r in csv.DictReader(f) if r["Name"]=="Aggregated")
    count=int(row["Request Count"]); failures=int(row["Failure Count"]); p95=float(row["95%"]); err=100*failures/max(1,count)
    passed=count>0 and p95<=a.p95_ms and err<1
    results.append({"users":n,"requests":count,"failures":failures,"error_pct":err,"p95_ms":p95,"rps":float(row["Requests/s"]),"pass":passed})
    with open(out/"summary.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    print(results[-1])
    if not passed: break
print("Highest tested passing user level:",max((r["users"] for r in results if r["pass"]),default=0))
