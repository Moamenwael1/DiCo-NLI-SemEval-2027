import os, random
from locust import HttpUser, task, between
TOKEN=os.environ["BENCHMARK_TOKEN"]
EXPECTED=os.getenv("EXPECTED_ROUTE","ensemble")
COLORS=["red","blue","green","black","white","yellow","silver"]
NOUNS=["car","bus","house","dog","chair","boat","tree","book","bicycle","train"]
MODIFIERS=["small","large","old","new","bright","dark","wooden","heavy"]
class SemanticUser(HttpUser):
    wait_time=between(.5,1.5)
    @task
    def predict(self):
        n=random.choice(NOUNS); a=f"a {random.choice(COLORS)} {random.choice(MODIFIERS)} {n}"; b=f"a {n}"
        if random.random()<.5: a,b=b,a
        with self.client.post("/api/predict",json={"text1":a,"text2":b},headers={"X-Benchmark-Token":TOKEN},name="/api/predict (uncached)",catch_response=True,timeout=45) as r:
            if r.status_code!=200: r.failure(f"HTTP {r.status_code}");return
            try:
                d=r.json()
                if d["served_by"]!=EXPECTED: r.failure(f"Expected {EXPECTED}, got {d['served_by']}")
                elif abs(sum(d["probabilities"].values())-1)>1e-5: r.failure("Invalid probabilities")
                else: r.success()
            except Exception as e: r.failure(f"Invalid response: {e}")
