# SemanticCheck AI — Cloud Deployment

SemEval 2027 Task 2 | English Track | Team 02-24-03403

## Models

- DeBERTa Cross-Entropy
- DeBERTa Consistency
- ModernBERT Optimized
- FLAN-T5 Prompt V2
- TF-IDF + Logistic Regression (independent fallback)

## Development Results

| Metric | Score |
|---|---:|
| Weighted F1 | 84.0064% |
| Soft Consistency | 86.6426% |
| Hard Consistency | 82.6715% |

These are original development evaluation results.
Deployment replay matched all 12 tested predictions.

## Actual Deployment

- GitHub Codespaces: 4 vCPU, 16 GB RAM.
- Docker Compose with independent API and model services.
- FastAPI backend and web interface.
- CPU inference with PyTorch 2.10.0 and Transformers 4.57.6.
- Automatic fallback, caching, bounded queue and monitoring.

## Measured Load Testing

| Mode | Users | Requests | Error Rate | P95 | Result |
|---|---:|---:|---:|---:|---|
| Ensemble | 6 | 212 | 0% | 7.8s | Pass |
| Ensemble | 7 | 211 | 0.47% | 9.2s | Pass |
| Ensemble | 8 | 214 | 0% | 10.98s | Fail |
| Fallback | 32 | 1786 | 0% | 26ms | Pass |

Acceptance criteria: P95 <= 10 seconds and errors < 1%.

Highest tested passing ensemble concurrency: 7 users.
Fallback capacity: at least 32 users.

## Running

Obtain the authorized model archive separately, extract it
into the project directory and configure the environment.

    docker compose up -d --build
    docker compose ps

Open forwarded port 8000.

## Fault Tolerance

Stop the primary model:

    docker compose stop model

Restore the primary model:

    docker compose start model

The gateway automatically uses the lightweight fallback
when the primary model is unavailable.

## Proposed Production Architecture

AWS ALB, autoscaling, Redis, SQS, RDS, S3 and CloudWatch
are proposed future production components.

AWS was not deployed or benchmarked.
The actual demonstration runs on GitHub Codespaces.

## Evidence

Benchmark results, screenshots and the bonus report are
provided separately in the submitted bonus package.

Private model weights and secrets are excluded from GitHub.
