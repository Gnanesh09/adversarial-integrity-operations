---
title: adversarial-integrity-ops-openenv
emoji: "🛡️"
colorFrom: red
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Adversarial Integrity Operations Env

An OpenEnv benchmark for trust-and-safety operations: discover, investigate, and contain coordinated malicious infrastructure while preserving precision and operating within budget.

## What This Environment Tests

Agents must:

- Explore a graph of `account/page/group/domain/wallet` entities.
- Request threat signals (`device_overlap`, `ip_risk`, `payment_link_reuse`).
- Set cluster confidence and request required intel-sharing.
- Enforce malicious nodes/clusters while minimizing benign collateral.
- Submit a final incident report to end the episode.

This is a sequential decision problem with explicit tradeoffs between coverage, precision, and efficiency.

## API

Core endpoints:

- `POST /reset`
- `POST /step`
- `GET /state`
- `GET /health`

Additional endpoints:

- `GET /web` interactive UI
- `GET /docs` OpenAPI docs

### Session Isolation

The server supports independent sessions, so concurrent evaluators do not share state.

- Create or reuse session via `POST /reset` with optional `session_id`.
- Use same session in `POST /step` and `GET /state` with:
  - query param: `?session_id=...`, or
  - header: `X-Session-Id: ...`

If omitted, session defaults to `default`.

## Tasks

1. `easy_single_cluster`
- Contain malicious cluster `C1`.
- Avoid benign cluster `C2`.
- Budget `20`, max steps `10`.

2. `medium_scam_funnel`
- Contain clusters `C1` and `C3`.
- Share intel for both clusters.
- Budget `24`, max steps `14`.

3. `hard_adaptive_campaign`
- Contain `C1` and `C3`, then adaptive second wave `C4`.
- Budget `32`, max steps `20`.

## Actions

Supported `action_type` values:

- `inspect_node`
- `expand_neighbors`
- `request_signal`
- `label_cluster`
- `set_cluster_confidence`
- `request_intel_share`
- `enforce_node`
- `enforce_cluster`
- `submit_report`

### Enforcement Guardrails

`enforce_cluster` requires:

- known `cluster_id`
- at least one discovered node in that cluster
- confidence set via `set_cluster_confidence`
- confidence above task threshold
- intel share requested for required target clusters

These guardrails prevent shortcut policies and enforce evidence-driven actions.

## Scoring

The deterministic grader outputs `submission_score` in `[0.0, 1.0]` using weighted metrics:

- discovered coverage
- precision
- cluster containment
- efficiency
- report submission
- intel-sharing coverage
- confidence quality
- wave completion (hard task)

The score is available in `step(...).info.submission_score`.

## Quick Start

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 7860
```

Health check:

```bash
curl http://localhost:7860/health
```

Reset:

```bash
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_name":"easy_single_cluster","session_id":"demo-1"}'
```

Step:

```bash
curl -X POST "http://localhost:7860/step?session_id=demo-1" \
  -H "Content-Type: application/json" \
  -d '{"action_type":"expand_neighbors","node_id":"A1","depth":2}'
```

State:

```bash
curl "http://localhost:7860/state?session_id=demo-1"
```

UI:

```bash
xdg-open http://localhost:7860/web
```

## Docker

```bash
docker build -t adversarial-integrity-openenv:latest .
docker run --rm -p 7860:7860 adversarial-integrity-openenv:latest
```

## Project Structure

```text
.
├── client.py
├── models.py
├── tasks.py
├── graders.py
├── task_graders.py
├── inference.py
├── openenv.yaml
├── server/
│   ├── app.py
│   ├── environment.py
│   └── main.py
└── static/
    └── index.html
```

## Inference Baseline

`inference.py` provides a baseline evaluation loop and emits required logs:

- `[START]`
- `[STEP]`
- `[END]`

Environment variables used:

- `API_BASE_URL`
- `MODEL_NAME`
- `HF_TOKEN` or `OPENAI_API_KEY`
- `ENV_BASE_URL` or `LOCAL_IMAGE_NAME`

## OpenEnv Manifest

Manifest: `openenv.yaml`

- server entrypoint: `server.app:app`
- client entrypoint: `client:AdversarialIntegrityEnv`
- typed models for action/observation/reward/state
- task graders for easy/medium/hard
