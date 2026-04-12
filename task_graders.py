from __future__ import annotations

from typing import Any, Dict

from graders import grade_episode


def _validate_output(score: float, metrics: Dict[str, float]) -> Dict[str, Any]:
    return {
        "score": max(0.0, min(1.0, float(score))),
        "metrics": {k: max(0.0, min(1.0, float(v))) for k, v in metrics.items()},
    }


def grade_easy_corridor_flight(payload: Dict[str, Any]) -> Dict[str, Any]:
    score, metrics = grade_episode(**payload)
    return _validate_output(score, metrics)


def grade_medium_urban_delivery(payload: Dict[str, Any]) -> Dict[str, Any]:
    score, metrics = grade_episode(**payload)
    return _validate_output(score, metrics)


def grade_hard_adversarial_rescue(payload: Dict[str, Any]) -> Dict[str, Any]:
    score, metrics = grade_episode(**payload)
    return _validate_output(score, metrics)
