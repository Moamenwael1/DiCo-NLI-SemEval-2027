import asyncio, os, time, sqlite3, hashlib, json, secrets
from contextlib import asynccontextmanager
from collections import OrderedDict
from pathlib import Path
import httpx
from fastapi import FastAPI, HTTPException, Request, Header
from fastapi.responses import FileResponse
from app.common import Pair, LABELS, result
MODEL_URL=os.getenv("MODEL_URL","http://model:8001")
MODEL_DIR=Path(os.getenv("MODEL_DIR","/models"))
DB=Path(os.getenv("DB_PATH","/data/requests.sqlite"))
TIMEOUT=float(os.getenv("PRIMARY_TIMEOUT","5"))
MAX_INFLIGHT=int(os.getenv("MAX_INFLIGHT","2"))
MAX_QUEUE=int(os.getenv("MAX_QUEUE","32"))
CACHE_SIZE=int(os.getenv("CACHE_SIZE","256"))
CACHE_TTL=float(os.getenv("CACHE_TTL","300"))
class Fallback:
    def __init__(self):
        import joblib
        self.v=joblib.load(MODEL_DIR/"baseline/tfidf_vectorizer.joblib")
        self.clf=joblib.load(MODEL_DIR/"baseline/logistic_regression.joblib")
        if set(self.clf.classes_)!=set(range(4)): raise RuntimeError("Fallback class mismatch")
    def predict(self,a,b):
        from scipy.sparse import hstack
        A=self.v.transform([a]); B=self.v.transform([b])
        X=hstack([A,B,abs(A-B),A.multiply(B)],format="csr")
        p=self.clf.predict_proba(X)[0]
        return result([p[list(self.clf.classes_).index(i)] for i in range(4)],"fallback_tfidf")
def init_db():
    DB.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(DB) as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("CREATE TABLE IF NOT EXISTS requests (ts REAL, mode TEXT, ms REAL, status INTEGER)")
def log(mode,ms,status):
    with sqlite3.connect(DB, timeout=5) as c:
        c.execute("INSERT INTO requests VALUES (?,?,?,?)",(time.time(),mode,ms,status))
def stats():
    with sqlite3.connect(DB) as c:
        rows=c.execute("SELECT mode,count(*),round(avg(ms),1) FROM requests GROUP BY mode").fetchall()
    return [{"mode":r[0],"count":r[1],"mean_ms":r[2]} for r in rows]
@asynccontextmanager
async def lifespan(app):
    init_db(); app.state.fallback=Fallback(); app.state.slots=asyncio.Semaphore(MAX_INFLIGHT)
    app.state.waiting=0; app.state.cache=OrderedDict()
    app.state.client=httpx.AsyncClient(trust_env=False,timeout=httpx.Timeout(TIMEOUT),limits=httpx.Limits(max_connections=MAX_INFLIGHT+4))
    yield
    await app.state.client.aclose()
app=FastAPI(title="SemanticCheck",lifespan=lifespan)
@app.get("/")
def index(): return FileResponse(Path(__file__).resolve().parents[1]/"static/index.html")
@app.get("/health")
async def health():
    try:
        r=await app.state.client.get(MODEL_URL+"/health",timeout=1)
        primary=r.status_code==200
    except httpx.HTTPError: primary=False
    return {"ready":True,"primary_ready":primary,"fallback_ready":True,"waiting":app.state.waiting}
@app.get("/api/stats")
def summary(): return {"requests":stats()}
@app.post("/api/predict")
async def predict(pair:Pair, x_benchmark_token: str|None=Header(default=None)):
    start=time.perf_counter(); mode="error"; status=503; reason=None
    token=os.getenv("BENCHMARK_TOKEN","")
    bypass=bool(token and x_benchmark_token and secrets.compare_digest(token,x_benchmark_token))
    key=hashlib.sha256(json.dumps([pair.text1,pair.text2],ensure_ascii=False).encode()).hexdigest()
    try:
        cache=app.state.cache
        if not bypass and key in cache:
            created,out=cache[key]
            if time.monotonic()-created<CACHE_TTL:
                cache.move_to_end(key);mode="cache";status=200
                return {**out,"served_by":mode,"latency_ms":round((time.perf_counter()-start)*1000,2)}
            del cache[key]
        if app.state.waiting>=MAX_QUEUE:
            reason="queue_full"
        else:
            app.state.waiting+=1
            try:
                async with asyncio.timeout(TIMEOUT):
                    async with app.state.slots:
                        r=await app.state.client.post(MODEL_URL+"/predict",json=pair.model_dump())
                        r.raise_for_status()
                        raw=r.json()
                        out=result([raw["probabilities"][l] for l in LABELS],"ensemble")
                        mode="ensemble";status=200
            except (TimeoutError,httpx.HTTPError,ValueError,KeyError,TypeError):
                reason="primary_unavailable_or_timeout"
            finally:
                app.state.waiting-=1
        if reason is not None:
            out=await asyncio.to_thread(app.state.fallback.predict,pair.text1,pair.text2)
            mode="fallback";status=200
        elif not bypass and CACHE_SIZE>0:
            cache[key]=(time.monotonic(),out);cache.move_to_end(key)
            while len(cache)>CACHE_SIZE: cache.popitem(last=False)
        return {**out,"served_by":mode,"fallback_reason":reason,"latency_ms":round((time.perf_counter()-start)*1000,2)}
    except Exception:
        status=503;mode="error"
        raise HTTPException(503,"Prediction temporarily unavailable")
    finally:
        await asyncio.to_thread(log,mode,(time.perf_counter()-start)*1000,status)
