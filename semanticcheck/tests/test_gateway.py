import os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import httpx
from fastapi.testclient import TestClient
from app import gateway
from app.common import result
class StubFallback:
    def predict(self,a,b): return result([.1,.2,.1,.6],"fallback_tfidf")
class GatewayTest(unittest.TestCase):
    def test_live_routing(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        with patch.object(gateway,"DB",Path(temp.name)/"db.sqlite"), patch.object(gateway,"Fallback",StubFallback), patch.dict(os.environ,{"BENCHMARK_TOKEN":"test-token"}):
            with TestClient(gateway.app) as c:
                model_state={"available":True,"calls":0}
                async def fake_post(url,json):
                    model_state["calls"]+=1
                    if not model_state["available"]: raise httpx.ConnectError("model down")
                    return httpx.Response(200,json=result([.1,.7,.1,.1],"ensemble"),request=httpx.Request("POST",url))
                with patch.object(gateway.app.state.client,"post",fake_post):
                    req={"text1":"red car","text2":"car"}
                    r=c.post("/api/predict",json=req)
                    self.assertEqual(r.status_code,200)
                    self.assertEqual(r.json()["served_by"],"ensemble")
                    self.assertEqual(r.json()["label"],"FORWARD_ENTAILMENT")
                    self.assertEqual(c.post("/api/predict",json=req).json()["served_by"],"cache")
                    self.assertEqual(model_state["calls"],1)
                    model_state["available"]=False
                    r=c.post("/api/predict",json=req,headers={"X-Benchmark-Token":"test-token"})
                    self.assertEqual(r.json()["served_by"],"fallback")
                    model_state["available"]=True
                    self.assertEqual(c.post("/api/predict",json=req,headers={"X-Benchmark-Token":"test-token"}).json()["served_by"],"ensemble")
                    self.assertEqual(c.post("/api/predict",json={"text1":" ","text2":"car"}).status_code,422)
                    stats=c.get("/api/stats").json()["requests"]
                    self.assertEqual(sum(x["count"] for x in stats),4)
                    self.assertEqual(c.get("/").status_code,200)
if __name__=="__main__":unittest.main()
