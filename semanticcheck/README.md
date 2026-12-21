# SemanticCheck AI — AWS bonus demo (implementation starter)

English directional inference, built from the team's verified development ensemble:
2 DeBERTa checkpoints, optimized ModernBERT, FLAN-T5 prompt V2. A saved TF-IDF + logistic regression model from the unified notebook is the independent fallback. The historical **84.0064% weighted F1 / 86.6426% SoftCons / 82.6715% HardCons** refers to the original development replay, not an AWS benchmark. The AWS deployment and throughput remain unmeasured.

## 1. AWS setup (do not create paid resources until credits and price are verified)
- Sign in to AWS / AWS Academy Learner Lab. Check remaining credits, permitted regions and instance types. In normal AWS accounts create a budget and actual spend notifications. Budget alerts are not hard spending caps. For Academy use its lab budget and controls.
- Recommended starting configuration, subject to your account: Ubuntu 24.04 x86-64, a **4 vCPU / 16 GiB RAM** EC2 such as m7i.xlarge if permitted, 30–40 GiB gp3 EBS. CPU is a cost-conscious starting point, not a promise of latency. Don't choose a GPU without checking price and credits. Use the regional EC2 estimated rate and include EBS/public IPv4 in cost.
- Security group: allow TCP 22 **My IP** only, no inbound 8000 or 8001. Download/store the key locally (never share it in chat or upload to Colab). Use a private SSH tunnel for the demo. The instance runs two containers on one VM; production multi-AZ design below is hypothetical.
- Connect: `ssh -i path/to/key.pem ubuntu@PUBLIC_IP`
- On EC2: `sudo apt update && sudo apt install -y docker.io docker-compose-v2 unzip`. Check `sudo docker compose version`. Package availability depends on the Ubuntu image; use official Docker installation instructions if unavailable.
- AWS docs: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/connect-to-linux-instance.html
- Budgets: https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-best-practices.html

## 2. Export the exact trained checkpoints from Drive
In a new Colab notebook (CPU is sufficient; no training), upload this ZIP, extract it, then run:
```python
from google.colab import drive
drive.mount('/content/drive')
```
```bash
!unzip -q SemanticCheck_AWS_Bonus.zip
!python semanticcheck/ops/package_models.py --root /content/drive/MyDrive/DiCo_NLI_Final_Project --output /content/drive/MyDrive/SemanticCheck_Models.zip
```
If you already extracted the V2 model archive into the correct folder, the exporter uses it; otherwise it uses the verified rescue ZIP. The archive will be ~3.1 GB. Download it privately from Drive to your computer. Do not commit weights, model pickles, or keys to a public repository. Use the saved trusted team artifacts only; joblib is not safe for untrusted files.

From your local computer (PowerShell, replace paths/IP):
```powershell
scp -i "C:\path\key.pem" "C:\path\SemanticCheck_AWS_Bonus.zip" ubuntu@PUBLIC_IP:~/
scp -i "C:\path\key.pem" "C:\path\SemanticCheck_Models.zip" ubuntu@PUBLIC_IP:~/
```
On EC2:
```bash
unzip SemanticCheck_AWS_Bonus.zip
cd semanticcheck
unzip ~/SemanticCheck_Models.zip
du -sh models/*
cp .env.example .env
python3 -c 'import secrets; print(secrets.token_hex(32))'
nano .env
# Replace BENCHMARK_TOKEN with that secret. Keep .env private.
sudo docker compose up -d --build
sudo docker compose logs -f model
```
Wait until model service reports startup complete. First startup reads all 4 models and verifies T5 tensor hash. The model is CPU only by default. Requirements pin transformers to the original verified version and fallback NumPy/scikit-learn to the recorded Colab snapshot (Python 3.13). Docker builds need outbound package downloads; if a recorded version is unavailable, inspect the original environment and revalidate the fallback rather than substituting silently.

## 3. Demo and replay
In a separate terminal on the computer:
```powershell
ssh -i "C:\path\key.pem" -L 8000:127.0.0.1:8000 ubuntu@PUBLIC_IP
```
Open http://localhost:8000. Click analyze, then swap phrases and analyze again; each prediction uses its two phrases independently. The probability bars represent model outputs, not calibrated guarantees. Confirm /health shows primary_ready and fallback_ready. A cached answer is explicitly labeled; the normal benchmark bypasses caching using the secret.

Locally unpack the starter for the load tools:
```powershell
cd semanticcheck
python -m pip install -r ops/requirements-load.txt
$env:BENCHMARK_TOKEN = "YOUR_RANDOM_SECRET"
python ops/replay_dev.py --dev ops/dev_input.csv --expected ops/dev_expected.csv --limit 12
```
For a full replay omit --limit (660 examples). No reference label or ID goes to the model. Any mismatch must be investigated; do not claim the new deployment has the original scores without replay. The gateway timeout defaults to 15s and can be increased for slow hardware prior to the benchmark. Recreate containers after changing .env.

## 4. Load test (actual, only your own deployment)
Pick and document the acceptance condition before testing, e.g. p95 <= 3000 ms and error < 1%. Use a separate load generator (your computer over the SSH tunnel); keep the hardware, latency target, wait time, test duration, cache mode, link and number of replicas fixed. Run warm-up and then:
```powershell
$env:EXPECTED_ROUTE = "ensemble"
python ops/run_steps.py --host http://127.0.0.1:8000 --levels 1,2,4,8,16,32,64 --seconds 120 --p95-ms 3000 --output load-results/normal
```
Each level is a separate run; scripts export every stage's HTML, CSV stats and history, including failures. Any fallback response counts as an error during a normal ensemble benchmark so that overload cannot falsely inflate capacity. The script stops at the first failing level and reports the highest *tested* passing level (not an exact global capacity; refine between passing/failing levels and repeat). If every level passes, increase until an SLO failure is observed or explicitly report a lower bound. If the first fails, report no passing level or choose a different hardware config and repeat transparently. Do not invent results. Capture CPU/memory via `sudo docker stats`, EC2 monitoring screenshots and Locust HTML charts. The test generator itself must not be bottlenecked.

### Actual fault test
On EC2: `sudo docker compose stop model`. The gateway remains alive, serves the saved lexical model, and reports primary_ready=false. On browser use a new phrase pair to avoid the normal cache. Then on the load generator:
```powershell
$env:EXPECTED_ROUTE = "fallback"
python ops/run_steps.py --levels 1,4 --seconds 60 --p95-ms 3000 --output load-results/failure
```
Capture the stopped service and fallback response screenshots plus raw outputs. Restore `sudo docker compose start model`, wait for health, verify ensemble again. This tests actual model process loss but not AZ loss.

## 5. Business and target architecture (design brief, not provisioned)
Customer: EdTech assessment tools and content-QA platforms. Compare two short English phrases for semantic equivalence or entailment direction. The product flags relations for review, not final grading or fact verification. Offer a usage-metered API to platform developers; hypothetical pricing can be chosen after measured cloud cost. Alternatives include general NLI models and LLM APIs. No market size or demand is asserted without evidence.
Production design: HTTPS ALB in two AZs -> replicated stateless API/autoscaling -> Redis/ElastiCache for shared exact-pair cache; SQS for slow async jobs -> model serving replicas sized by measured model latency; dedicated lightweight fallback independently available. RDS multi-AZ metadata, S3 private artifact storage with versioning, least-privilege IAM role, TLS, input limits, CloudWatch metrics/alarms on error, latency, CPU/memory, and queue age. Health checks, bounded retries with jitter on transient network errors only, circuit breaker and deadlines route to fallback. Scale by measured CPU/queue depth/latency. Model readiness gates traffic. Cost estimate requires region and actual resource rates. No production ALB/SQS/Redis/RDS/HA is deployed by this starter. Actual demo uses a bounded in-memory waiting queue and TTL cache, SQLite metadata, independent Docker services, and no request text in logs. It is intentionally private via SSH tunnel. Public production needs auth, TLS, quotas, network isolation, persistence and observability.

Cost per 1,000 successful ensemble requests for each steady-state load level = 1000 × (total hourly cost of EC2 + storage/IPv4/other applicable hourly charges) / (3600 × successful ensemble requests/sec), plus per-request service costs if any. Use actual invoice or pricing calculator, measured throughput from normal benchmark, and avoid claiming credits reduce underlying operating cost. Show low traffic and peak traffic separately; idle costs matter.

## 6. Cleanup & deliverables
Download normal/failure Locust reports and screenshots. Keep models and results privately. Stop/terminate resources after demo according to the lab rules; termination can delete EBS data, so preserve needed evidence first. Check that unused EBS volumes/snapshots/public IP and other chargeable resources are removed. Deliver the bonus PDF with actual cost, graph, measured concurrency, architecture diagram, business plan and raw data. Starter code is not the completed bonus.

## Local checks
`python -m unittest discover -s tests -v` tests gateway routing with stubbed inference, cache, validation and fallback. It is not a model quality or cloud test.
