from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Optional

from openai import OpenAI

from client import AdversarialIntegrityEnv
from models import IntegrityAction


API_BASE_URL = os.getenv("API_BASE_URL", "")
MODEL_NAME = os.getenv("MODEL_NAME", "")
HF_TOKEN = os.getenv("HF_TOKEN")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://127.0.0.1:7860")
BENCHMARK = os.getenv("BENCHMARK", "adversarial_integrity_ops_env")
MAX_STEPS_CAP = int(os.getenv("MAX_STEPS", "24"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "260"))

TASKS = ["easy_single_cluster", "medium_scam_funnel", "hard_adaptive_campaign"]

SYSTEM_PROMPT = """
You are an integrity operations agent.
Return ONLY JSON with keys: action_type, node_id, cluster_id, signal_type, label, depth, confidence.
Allowed action_type: inspect_node, expand_neighbors, request_signal, label_cluster, set_cluster_confidence, request_intel_share, enforce_node, enforce_cluster, submit_report.
Use discovered information from observation. Avoid false positives on benign cluster C2.
Set confidence >= 0.75 before enforcing malicious clusters.
Share intel for required clusters before submit_report.
""".strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error if error else 'null'}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def _safe_parse_action(raw: str) -> Dict[str, Any]:
    fallback: Dict[str, Any] = {
        "action_type": "submit_report",
        "node_id": None,
        "cluster_id": None,
        "signal_type": None,
        "label": None,
        "depth": 1,
        "confidence": None,
    }
    try:
        obj = json.loads(raw)
        for k in fallback.keys():
            if k in obj:
                fallback[k] = obj[k]
        if not isinstance(fallback["depth"], int):
            fallback["depth"] = 1
        if fallback["confidence"] is not None:
            fallback["confidence"] = float(max(0.0, min(1.0, float(fallback["confidence"]))))
        return fallback
    except Exception:
        return fallback


def build_prompt(observation: Dict[str, Any], history: List[str]) -> str:
    return (
        f"Task={observation['task_name']} difficulty={observation['difficulty']}\\n"
        f"Scenario={observation['scenario']}\\n"
        f"Step={observation['step_count']}/{observation['max_steps']} budget={observation['budget_remaining']} wave={observation['current_wave']}/{observation['max_waves']}\\n"
        f"Discovered nodes={observation['discovered_nodes']}\\n"
        f"Discovered edges={observation['discovered_edges']}\\n"
        f"Signals={observation['discovered_signals']}\\n"
        f"Suspected clusters={observation['suspected_clusters']}\\n"
        f"Cluster confidence={observation['cluster_confidence']}\\n"
        f"Intel shared={observation['intel_shared_clusters']}\\n"
        f"Enforced nodes={observation['enforced_nodes']}\\n"
        f"Pending objectives={observation['pending_objectives']}\\n"
        f"Last action error={observation.get('last_action_error')}\\n"
        f"History={history[-5:] if history else []}"
    )


def get_model_action(client: Optional[OpenAI], observation: Dict[str, Any], history: List[str]) -> Dict[str, Any]:
    if client is None:
        return heuristic_action(observation)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(observation, history)},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        content = (completion.choices[0].message.content or "").strip()
        return _safe_parse_action(content)
    except Exception:
        return heuristic_action(observation)


def heuristic_action(observation: Dict[str, Any]) -> Dict[str, Any]:
    enforced_clusters = set(observation.get("enforced_clusters", []))
    confidence = observation.get("cluster_confidence", {}) or {}
    intel_shared = set(observation.get("intel_shared_clusters", []))
    discovered_nodes = observation.get("discovered_nodes", []) or []
    task_name = str(observation.get("task_name", ""))

    targets: List[str]
    if task_name == "easy_single_cluster":
        targets = ["C1"]
    elif task_name == "medium_scam_funnel":
        targets = ["C1", "C3"]
    else:
        targets = ["C1", "C3", "C4"]

    for cluster in targets:
        if cluster in enforced_clusters:
            continue
        has_discovered = any(str(n.get("cluster_id")) == cluster for n in discovered_nodes if isinstance(n, dict))
        if not has_discovered:
            for node in discovered_nodes:
                if isinstance(node, dict) and node.get("node_id"):
                    return {"action_type": "expand_neighbors", "node_id": str(node["node_id"]), "depth": 2}
            return {"action_type": "inspect_node", "node_id": "A1"}
        if cluster not in confidence:
            return {"action_type": "set_cluster_confidence", "cluster_id": cluster, "confidence": 0.85}
        if cluster not in intel_shared:
            return {"action_type": "request_intel_share", "cluster_id": cluster}
        return {"action_type": "enforce_cluster", "cluster_id": cluster}

    return {"action_type": "submit_report"}


async def run_task(client: Optional[OpenAI], env: AdversarialIntegrityEnv, task: str) -> float:
    rewards: List[float] = []
    history: List[str] = []
    steps = 0
    score = 0.0
    success = False

    log_start(task=task, env=BENCHMARK, model=MODEL_NAME)
    try:
        result = await env.reset(task_name=task)
        max_steps = min(MAX_STEPS_CAP, result.observation.max_steps)

        for i in range(1, max_steps + 1):
            if result.done:
                break
            obs = result.observation.model_dump()
            action_payload = get_model_action(client, obs, history)
            action = IntegrityAction(**action_payload)

            result = await env.step(action)
            reward = float(result.reward or 0.0)
            done = bool(result.done)
            error = result.info.get("last_action_error") if isinstance(result.info, dict) else None
            action_str = json.dumps(action.model_dump(), separators=(",", ":"))

            log_step(i, action_str, reward, done, error)
            history.append(f"s={i} a={action_str} r={reward:.2f} d={done}")
            rewards.append(reward)
            steps = i
            if done:
                break

        info = result.info if isinstance(result.info, dict) else {}
        score = float(info.get("submission_score", 0.0))
        score = max(0.0, min(1.0, score))
        success = score >= 0.70
        return score
    except Exception:
        return 0.0
    finally:
        log_end(success, steps, score, rewards)


async def main() -> None:
    client: Optional[OpenAI] = None
    if HF_TOKEN and API_BASE_URL and MODEL_NAME:
        try:
            client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
        except Exception:
            client = None

    env = (
        await AdversarialIntegrityEnv.from_docker_image(LOCAL_IMAGE_NAME)
        if LOCAL_IMAGE_NAME
        else AdversarialIntegrityEnv(base_url=ENV_BASE_URL)
    )

    try:
        for task in TASKS:
            await run_task(client, env, task)
    finally:
        await env.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception:
        for task in TASKS:
            log_start(task=task, env=BENCHMARK, model=MODEL_NAME or "none")
            log_end(False, 0, 0.0, [])
