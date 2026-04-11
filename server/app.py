from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import Body, FastAPI, Header, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from models import IntegrityAction, IntegrityState, StepResult, TaskName
from server.environment import AdversarialIntegrityEnvironment


class ResetRequest(BaseModel):
    task_name: Optional[TaskName] = None
    session_id: Optional[str] = None


DEFAULT_TASK: TaskName = os.getenv("INTEGRITY_TASK", "easy_single_cluster")  # type: ignore[assignment]
app = FastAPI(title="Adversarial Integrity Operations Env", version="2.0.0")
_SESSION_LOCK = threading.Lock()
_SESSIONS: dict[str, tuple[threading.Lock, AdversarialIntegrityEnvironment]] = {}


def _resolve_session_id(
    session_id: Optional[str] = None,
    query_session_id: Optional[str] = None,
    header_session_id: Optional[str] = None,
) -> str:
    resolved = session_id or query_session_id or header_session_id
    cleaned = (resolved or "default").strip()
    return cleaned or "default"


def _get_or_create_session(session_id: str) -> tuple[threading.Lock, AdversarialIntegrityEnvironment]:
    with _SESSION_LOCK:
        runtime = _SESSIONS.get(session_id)
        if runtime is None:
            env = AdversarialIntegrityEnvironment(task_name=DEFAULT_TASK)
            runtime = (threading.Lock(), env)
            _SESSIONS[session_id] = runtime
        return runtime


@app.get("/", response_class=HTMLResponse)
def root() -> str:
    html_path = Path(__file__).resolve().parent.parent / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.post("/reset", response_model=StepResult)
def reset(payload: Optional[ResetRequest] = Body(default=None)) -> StepResult:
    task_name = payload.task_name if payload else None
    session_id = _resolve_session_id(session_id=(payload.session_id if payload else None))
    session_lock, env = _get_or_create_session(session_id)
    with session_lock:
        observation = env.reset(task_name=task_name)
    return StepResult(
        observation=observation,
        reward=0.0,
        done=False,
        info={"task_name": observation.task_name, "session_id": session_id},
    )


@app.post("/step", response_model=StepResult)
def step(
    action: IntegrityAction,
    session_id: Optional[str] = Query(default=None),
    x_session_id: Optional[str] = Header(default=None, alias="X-Session-Id"),
) -> StepResult:
    resolved_session_id = _resolve_session_id(query_session_id=session_id, header_session_id=x_session_id)
    session_lock, env = _get_or_create_session(resolved_session_id)
    with session_lock:
        observation, reward, done, info = env.step(action)
    info["session_id"] = resolved_session_id
    return StepResult(observation=observation, reward=reward, done=done, info=info)


@app.get("/state", response_model=IntegrityState)
def state(
    session_id: Optional[str] = Query(default=None),
    x_session_id: Optional[str] = Header(default=None, alias="X-Session-Id"),
) -> IntegrityState:
    resolved_session_id = _resolve_session_id(query_session_id=session_id, header_session_id=x_session_id)
    session_lock, env = _get_or_create_session(resolved_session_id)
    with session_lock:
        return env.state()


@app.get("/web", response_class=HTMLResponse)
def web_ui() -> str:
    html_path = Path(__file__).resolve().parent.parent / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")


def main() -> None:
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
