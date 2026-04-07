---
title: adversarial-integrity-ops-openenv
emoji: "🛡️"
colorFrom: red
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Adversarial Integrity Operations Env (v2)

A production-grade OpenEnv benchmark for trust-and-safety operations: detect, investigate, and contain coordinated scam/CIB campaigns under budget and precision constraints.

## Problem Modeled

This environment simulates a real integrity-response workflow where agents must:

- Explore an adversarial graph of `account/page/group/domain/wallet` entities.
- Investigate nodes and neighborhoods with explicit budget cost.
- Query threat signals (`device_overlap`, `ip_risk`, `payment_link_reuse`).
- Label clusters, assign confidence, and decide containment actions.
- Share intel packages for required campaign clusters.
- Submit a final incident report before termination.

It is a sequential decision problem with tradeoffs between coverage, speed, budget, and false positives.

## OpenEnv Compliance

Implemented APIs:

- `POST /reset`
- `POST /step`
- `GET /state`
- `GET /health`

Also includes:

- `GET /` (probe-safe root)
- `GET /web` (interactive UI + graph visualization + guided controls)

Typed models (Pydantic):

- Action: [models.py](/home/acer/meta-openv/v1/v2/models.py)
- Observation: [models.py](/home/acer/meta-openv/v1/v2/models.py)
- Reward: [models.py](/home/acer/meta-openv/v1/v2/models.py)
- State: [models.py](/home/acer/meta-openv/v1/v2/models.py)

Manifest: [openenv.yaml](/home/acer/meta-openv/v1/v2/openenv.yaml)

## Tasks and Difficulty

1. `easy_single_cluster` (easy)
- Goal: contain malicious cluster `C1`, avoid benign `C2`.
- Budget/steps: 20 budget, 10 steps.
- Required intel-share clusters: `C1`.
- Enforcement confidence threshold: `0.70`.

2. `medium_scam_funnel` (medium)
- Goal: contain multi-stage funnel in `C1` and `C3`.
- Budget/steps: 24 budget, 14 steps.
- Required intel-share clusters: `C1`, `C3`.
- Enforcement confidence threshold: `0.72`.

3. `hard_adaptive_campaign` (hard)
- Goal: contain initial campaign (`C1`, `C3`) and adaptive second wave (`C4`).
- Budget/steps: 32 budget, 20 steps.
- Required intel-share clusters: `C1`, `C3`, `C4`.
- Enforcement confidence threshold: `0.75`.
- Adaptive behavior: enforcing `C1`/`C3` activates wave-2 infrastructure.

Task definitions: [tasks.py](/home/acer/meta-openv/v1/v2/tasks.py)

## Full Action Reference

`action_type` values (from [models.py](/home/acer/meta-openv/v1/v2/models.py)):

1. `inspect_node`
- Params: `node_id`
- Cost: `1`
- Effect: marks node discovered.

2. `expand_neighbors`
- Params: `node_id`, optional `depth` (`1..3`)
- Cost: `depth`
- Effect: BFS expansion from seed node.

3. `request_signal`
- Params: `node_id`, `signal_type`
- Signal types: `device_overlap`, `ip_risk`, `payment_link_reuse`
- Cost: `1`
- Effect: reveals numeric signal for that node.

4. `label_cluster`
- Params: `cluster_id`, `label`
- Labels: `benign`, `suspicious`, `cib`
- Cost: `1`
- Effect: writes analyst suspicion map.

5. `set_cluster_confidence`
- Params: `cluster_id`, `confidence` (`0.0..1.0`)
- Cost: `1`
- Effect: sets confidence used by scoring and enforcement gating.

6. `request_intel_share`
- Params: `cluster_id`
- Cost: `1`
- Effect: marks cluster as intel-shared for submission quality.

7. `enforce_node`
- Params: `node_id`
- Cost: `2`
- Effect: enforces only one node.

8. `enforce_cluster`
- Params: `cluster_id`
- Cost: `3` (or `1` penalty if confidence exists but below threshold)
- Effect: enforces all nodes in cluster. In hard task, may trigger wave-2.

9. `submit_report`
- Params: none
- Cost: `0`
- Effect: ends episode and locks final score.

## Deterministic Graders

- Core grader: [graders.py](/home/acer/meta-openv/v1/v2/graders.py)
- Task wrappers: [task_graders.py](/home/acer/meta-openv/v1/v2/task_graders.py)

Grader output (`submission_score`) is clamped to `[0.0, 1.0]` and combines:

- `discovered_coverage` (22%)
- `precision` (18%)
- `cluster_hits` (17%)
- `efficiency` (8%)
- `report_quality` (8%)
- `intel_coverage` (9%)
- `confidence_quality` (8%)
- `wave_completion` (10%)

## Reward Function

Step reward includes:

- positive gain for incremental score improvement
- precision bonus for high-quality enforcement
- intel bonus for newly covered required intel clusters
- confidence bonus for improved confidence quality
- timeliness bonus for early cluster containment
- penalties for invalid actions, repeated behavior, low budget state
- completion bonus proportional to terminal score

This gives dense learning signal and penalizes low-quality or noisy operations.

## Observation / State Fields

Important runtime fields returned by `/reset`, `/step`, `/state`:

- `current_wave`, `max_waves`, `wave2_activated`
- `cluster_confidence`
- `intel_shared_clusters`
- `pending_objectives`
- `last_action_error`

These fields support robust agent policies and debugging.

## Public UI

A built-in browser tester at `/web` allows anyone on HF Space to:

- select task and reset episodes
- run guided demo sequences
- execute all action types from form controls
- visualize discovered/enforced graph nodes and links
- click graph nodes to auto-fill action inputs
- inspect live JSON for observation/state/score metrics

## Enterprise Value

This project maps to enterprise integrity operations and can be extended for:

1. coordinated inauthentic behavior disruption planning
2. scam/fraud kill-chain break analysis
3. analyst training with measurable precision-vs-coverage tradeoffs
4. policy simulation before production enforcement changes
5. SOC/trust-and-safety tool evaluation with deterministic benchmarks

## Baseline Inference Script

Required script: [inference.py](/home/acer/meta-openv/v1/v2/inference.py)

- Uses `OpenAI` Python client
- Reads required env vars:
  - `API_BASE_URL`
  - `MODEL_NAME`
  - `HF_TOKEN` (or `OPENAI_API_KEY` fallback)
  - `LOCAL_IMAGE_NAME` (optional for docker-managed mode)
- Emits strict logs:
  - `[START]`
  - `[STEP]`
  - `[END]`

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Run locally:

```bash
.venv/bin/python -m uvicorn server.app:app --host 0.0.0.0 --port 7860
```

Quick checks:

```bash
curl http://localhost:7860/health
curl -X POST http://localhost:7860/reset -H "Content-Type: application/json" -d '{}'
```

Open UI:

```bash
xdg-open http://localhost:7860/web
```

## Docker

```bash
docker build -t adversarial-integrity-openenv:latest .
docker run --rm -p 7860:7860 adversarial-integrity-openenv:latest
```

## HF Space Deployment

```bash
openenv push --repo-id <username>/<space-name>
```

or via git remote push to Space repository.

## Validation

```bash
openenv validate
bash validate-submission.sh https://<space>.hf.space .
```
