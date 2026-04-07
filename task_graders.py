from __future__ import annotations

from typing import Dict, Set

from graders import grade_episode
from tasks import TASKS


# Form schema expected by validator wrappers.
# {
#   "discovered_nodes": ["A1", ...],
#   "enforced_nodes": ["A1", ...],
#   "enforced_clusters": ["C1", ...],
#   "report_submitted": true,
#   "budget_remaining": 10,
# }

def _grade(task_key: str, form: Dict[str, object]) -> float:
    discovered_nodes = set(str(x) for x in form.get("discovered_nodes", []))
    enforced_nodes = set(str(x) for x in form.get("enforced_nodes", []))
    enforced_clusters = set(str(x) for x in form.get("enforced_clusters", []))
    report_submitted = bool(form.get("report_submitted", False))
    budget_remaining = int(form.get("budget_remaining", 0))

    score, _ = grade_episode(
        task=TASKS[task_key],
        discovered_nodes=discovered_nodes,
        enforced_nodes=enforced_nodes,
        enforced_clusters=enforced_clusters,
        report_submitted=report_submitted,
        budget_remaining=budget_remaining,
    )
    return score


def grade_easy_single_cluster(form: Dict[str, object]) -> float:
    return _grade("easy_single_cluster", form)


def grade_medium_scam_funnel(form: Dict[str, object]) -> float:
    return _grade("medium_scam_funnel", form)


def grade_hard_adaptive_campaign(form: Dict[str, object]) -> float:
    return _grade("hard_adaptive_campaign", form)
