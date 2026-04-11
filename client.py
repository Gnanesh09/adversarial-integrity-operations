from __future__ import annotations

import asyncio
import socket
import subprocess
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx

from models import IntegrityAction, IntegrityState, StepResult, TaskName


@dataclass
class _ContainerHandle:
    container_id: str


class AdversarialIntegrityEnv:
    def __init__(self, base_url: str = "http://127.0.0.1:7860", container: Optional[_ContainerHandle] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._container = container
        self.session_id = str(uuid.uuid4())
        self._client = httpx.AsyncClient(timeout=30.0)

    async def __aenter__(self) -> "AdversarialIntegrityEnv":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        await self.close()

    @classmethod
    async def from_docker_image(cls, image_name: Optional[str]) -> "AdversarialIntegrityEnv":
        if not image_name:
            raise ValueError("image_name is required for from_docker_image")

        port = _find_free_port()
        process = await asyncio.create_subprocess_exec(
            "docker", "run", "-d", "-p", f"{port}:7860", image_name,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await process.communicate()
        if process.returncode != 0:
            raise RuntimeError(f"docker run failed: {err.decode().strip()}")

        env = cls(base_url=f"http://127.0.0.1:{port}", container=_ContainerHandle(container_id=out.decode().strip()))

        for _ in range(40):
            try:
                res = await env._client.get(f"{env.base_url}/health")
                if res.status_code == 200:
                    return env
            except Exception:
                pass
            await asyncio.sleep(0.25)

        await env.close()
        raise RuntimeError("timed out waiting for container health")

    async def reset(self, task_name: Optional[TaskName] = None, session_id: Optional[str] = None) -> StepResult:
        if session_id:
            self.session_id = session_id
        payload: Dict[str, Any] = {"session_id": self.session_id}
        if task_name:
            payload["task_name"] = task_name
        res = await self._client.post(f"{self.base_url}/reset", json=payload)
        res.raise_for_status()
        out = StepResult.model_validate(res.json())
        if isinstance(out.info, dict) and isinstance(out.info.get("session_id"), str):
            self.session_id = str(out.info["session_id"])
        return out

    async def step(self, action: IntegrityAction) -> StepResult:
        res = await self._client.post(
            f"{self.base_url}/step",
            params={"session_id": self.session_id},
            json=action.model_dump(),
        )
        res.raise_for_status()
        return StepResult.model_validate(res.json())

    async def state(self) -> IntegrityState:
        res = await self._client.get(f"{self.base_url}/state", params={"session_id": self.session_id})
        res.raise_for_status()
        return IntegrityState.model_validate(res.json())

    async def close(self) -> None:
        try:
            await self._client.aclose()
        finally:
            if self._container:
                subprocess.run(["docker", "rm", "-f", self._container.container_id], check=False, capture_output=True)
                self._container = None


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        _, port = s.getsockname()
        return int(port)
