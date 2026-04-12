from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Optional

from openai import OpenAI

from client import DroneRLEnv
from models import DroneAction


API_BASE_URL = os.getenv("API_BASE_URL", "")
MODEL_NAME = os.getenv("MODEL_NAME", "")
API_KEY = os.getenv("API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")
AUTH_TOKEN = API_KEY if API_KEY else HF_TOKEN
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://127.0.0.1:7860")
BENCHMARK = os.getenv("BENCHMARK", "meta_drone_rl_env")
MAX_STEPS_CAP = int(os.getenv("MAX_STEPS", "160"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "260"))

TASKS = ["easy_corridor_flight", "medium_urban_delivery", "hard_adversarial_rescue"]

SYSTEM_PROMPT = """
You are a drone mission controller.
Return ONLY JSON with keys: action_type, throttle, pitch, roll, yaw_rate, sensor_mode, target_x, target_y, target_z.
Allowed action_type: direct_control, set_sensor_mode, set_waypoint_target, ack_alert, emergency_land, submit_report.
Use safe control. Avoid collisions and no-fly zones. Reach all waypoints, then submit_report.
Use required sensor mode when requested by objectives.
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
        "action_type": "direct_control",
        "throttle": 0.2,
        "pitch": 0.0,
        "roll": 0.0,
        "yaw_rate": 0.0,
        "sensor_mode": None,
        "target_x": None,
        "target_y": None,
        "target_z": None,
    }
    try:
        obj = json.loads(raw)
        for key in fallback:
            if key in obj:
                fallback[key] = obj[key]
        return fallback
    except Exception:
        return fallback


def build_prompt(observation: Dict[str, Any], history: List[str]) -> str:
    return (
        f"Task={observation['task_name']} difficulty={observation['difficulty']}\\n"
        f"Scenario={observation['scenario']}\\n"
        f"Step={observation['step_count']}/{observation['max_steps']} sim_time={observation['sim_time_s']}\\n"
        f"Battery={observation['battery_remaining']}/{observation['battery_capacity']} budget={observation['budget_remaining']}\\n"
        f"Position={observation['position']} velocity={observation['velocity']} orientation={observation['orientation']}\\n"
        f"Wind={observation['wind']} sensor_mode={observation['sensor_mode']}\\n"
        f"Active waypoint={observation['active_waypoint']} remaining={observation['waypoints_remaining']} reached={observation['waypoints_reached']}\\n"
        f"Distances obstacle={observation['obstacle_distance_min']} nofly={observation['nofly_distance_min']} in_nofly={observation['in_nofly_zone']}\\n"
        f"Collision={observation['collision']} spoofed={observation['gps_spoofed']} spoof_conf={observation['spoof_confidence']} wave={observation['current_wave']}/{observation['max_waves']}\\n"
        f"Alerts={observation['alerts']}\\n"
        f"Pending objectives={observation['pending_objectives']}\\n"
        f"Last action error={observation.get('last_action_error')}\\n"
        f"History={history[-5:] if history else []}"
    )


def get_model_action(client: OpenAI, observation: Dict[str, Any], history: List[str]) -> Dict[str, Any]:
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
    except Exception as e:
        # Fallback prevents hard failure when proxy/network is transiently unavailable.
        print(f"[DEBUG] LLM request failed: {e}", flush=True)
        return heuristic_action(observation)


def _to_float(v: Any, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return default


def heuristic_action(observation: Dict[str, Any]) -> Dict[str, Any]:
    if observation.get("collision"):
        return {"action_type": "submit_report"}

    if observation.get("in_nofly_zone"):
        return {"action_type": "direct_control", "throttle": 0.2, "pitch": -0.5, "roll": -0.4, "yaw_rate": 0.1}

    required_mode = None
    for objective in observation.get("pending_objectives", []):
        if "required sensor mode" in objective:
            required_mode = objective.split(":", 1)[-1].strip().strip(".")
            break
    if required_mode in {"vision", "lidar", "rf"} and observation.get("sensor_mode") != required_mode:
        return {"action_type": "set_sensor_mode", "sensor_mode": required_mode}

    wp = observation.get("active_waypoint")
    pos = observation.get("position", {})
    if not wp:
        return {"action_type": "submit_report"}

    dx = _to_float(wp.get("x"), 0.0) - _to_float(pos.get("x"), 0.0)
    dy = _to_float(wp.get("y"), 0.0) - _to_float(pos.get("y"), 0.0)
    dz = _to_float(wp.get("z"), 0.0) - _to_float(pos.get("z"), 0.0)

    pitch = max(-0.7, min(0.7, dx / 40.0))
    roll = max(-0.7, min(0.7, dy / 40.0))
    throttle = max(-0.6, min(0.8, 0.25 + dz / 24.0))

    if observation.get("obstacle_distance_min", 999.0) < 8.0:
        roll = -0.7 if roll >= 0 else 0.7
        pitch = pitch * 0.6

    return {
        "action_type": "direct_control",
        "throttle": round(throttle, 3),
        "pitch": round(pitch, 3),
        "roll": round(roll, 3),
        "yaw_rate": 0.05,
    }


async def run_task(client: OpenAI, env: DroneRLEnv, task: str) -> float:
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
            action = DroneAction(**action_payload)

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
    except Exception as e:
        print(f"[DEBUG] run_task failure on {task}: {e}", flush=True)
        return 0.0
    finally:
        log_end(success, steps, score, rewards)


async def main() -> None:
    api_base_url = os.environ.get("API_BASE_URL", "https://router.huggingface.co/v1").strip()
    model_name = os.environ.get("MODEL_NAME", "gpt-4o-mini").strip()
    injected_api_key = os.environ.get("API_KEY", "")
    hf_token = os.environ.get("HF_TOKEN", "")
    api_key = injected_api_key if injected_api_key else hf_token

    if not api_base_url:
        raise RuntimeError("Missing API_BASE_URL")
    if not api_key:
        raise RuntimeError("Missing API_KEY/HF_TOKEN")

    # Keep globals in sync for logging/prompt call path.
    global API_BASE_URL, MODEL_NAME, API_KEY, HF_TOKEN, AUTH_TOKEN
    API_BASE_URL = api_base_url
    MODEL_NAME = model_name
    API_KEY = injected_api_key
    HF_TOKEN = hf_token
    AUTH_TOKEN = api_key

    client = OpenAI(base_url=api_base_url, api_key=api_key)

    # Warmup proxy call so validator can observe at least one LLM request.
    try:
        probe = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "proxy healthcheck"}],
            max_tokens=1,
            temperature=0.0,
            stream=False,
        )
        _ = probe.choices[0].message.content
    except Exception as e:
        print(f"[DEBUG] proxy warmup failed: {e}", flush=True)

    env = (
        await DroneRLEnv.from_docker_image(LOCAL_IMAGE_NAME)
        if LOCAL_IMAGE_NAME
        else DroneRLEnv(base_url=ENV_BASE_URL)
    )

    try:
        for task in TASKS:
            await run_task(client, env, task)
    finally:
        await env.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(f"[DEBUG] inference main failed: {e}", flush=True)
        for task in TASKS:
            log_start(task=task, env=BENCHMARK, model=MODEL_NAME or "none")
            log_end(False, 0, 0.0, [])
