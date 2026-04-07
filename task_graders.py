from __future__ import annotations

from typing import Dict

from graders import grade_episode
from tasks import TASKS


# Form schema for wrapper graders:
# {
#   "discovered_nodes": ["A1"],
#   "enforced_nodes": ["A1"],
#   "enforced_clusters": ["C1"],
#   "report_submitted": true,
#   "budget_remaining": 10,
#   "cluster_confidence": {"C1": 0.88},
#   "intel_shared_clusters": ["C1"],
#   "wave_completion": 1.0
# }

def _grade(task_key: str, form: Dict[str, object]) -> float:
    task = TASKS[task_key]
    discovered_nodes = set(str(x) for x in form.get("discovered_nodes", []))
    enforced_nodes = set(str(x) for x in form.get("enforced_nodes", []))
    enforced_clusters = set(str(x).upper() for x in form.get("enforced_clusters", []))
    report_submitted = bool(form.get("report_submitted", False))
    budget_remaining = int(form.get("budget_remaining", 0))

    raw_conf = form.get("cluster_confidence", {})
    cluster_confidence = {
        str(k).upper(): float(v)
        for k, v in (raw_conf.items() if isinstance(raw_conf, dict) else [])
    }
    intel_shared_clusters = set(str(x).upper() for x in form.get("intel_shared_clusters", []))
    wave_completion = float(form.get("wave_completion", 1.0))

    score, _ = grade_episode(
        task=task,
        discovered_nodes=discovered_nodes,
        enforced_nodes=enforced_nodes,
        enforced_clusters=enforced_clusters,
        report_submitted=report_submitted,
        budget_remaining=budget_remaining,
        cluster_confidence=cluster_confidence,
        intel_shared_clusters=intel_shared_clusters,
        wave_completion=wave_completion,
    )
    return score


def grade_easy_single_cluster(form: Dict[str, object]) -> float:
    return _grade("easy_single_cluster", form)


def grade_medium_scam_funnel(form: Dict[str, object]) -> float:
    return _grade("medium_scam_funnel", form)


def grade_hard_adaptive_campaign(form: Dict[str, object]) -> float:
    return _grade("hard_adaptive_campaign", form)
