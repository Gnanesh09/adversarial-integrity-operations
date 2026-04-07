from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import Body, FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from models import IntegrityAction, IntegrityState, StepResult, TaskName
from server.environment import AdversarialIntegrityEnvironment


class ResetRequest(BaseModel):
    task_name: Optional[TaskName] = None


DEFAULT_TASK: TaskName = os.getenv("INTEGRITY_TASK", "easy_single_cluster")  # type: ignore[assignment]
ENV = AdversarialIntegrityEnvironment(task_name=DEFAULT_TASK)
app = FastAPI(title="Adversarial Integrity Operations Env", version="2.0.0")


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
    observation = ENV.reset(task_name=task_name)
    return StepResult(observation=observation, reward=0.0, done=False, info={"task_name": observation.task_name})


@app.post("/step", response_model=StepResult)
def step(action: IntegrityAction) -> StepResult:
    observation, reward, done, info = ENV.step(action)
    return StepResult(observation=observation, reward=reward, done=done, info=info)


@app.get("/state", response_model=IntegrityState)
def state() -> IntegrityState:
    return ENV.state()


@app.get("/web", response_class=HTMLResponse)
def web_ui() -> str:
    html_path = Path(__file__).resolve().parent.parent / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")


def main() -> None:
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
