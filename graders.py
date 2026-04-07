from __future__ import annotations

from typing import Dict, Set, Tuple

from tasks import TaskSpec


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def grade_episode(
    task: TaskSpec,
    discovered_nodes: Set[str],
    enforced_nodes: Set[str],
    enforced_clusters: Set[str],
    report_submitted: bool,
    budget_remaining: int,
) -> Tuple[float, Dict[str, float]]:
    target_nodes = task.target_malicious_nodes
    benign_nodes = {nid for nid, node in task.nodes.items() if not node.malicious}

    discovered_coverage = _safe_div(len(discovered_nodes & target_nodes), len(target_nodes))

    true_positives = len(enforced_nodes & target_nodes)
    false_positives = len(enforced_nodes & benign_nodes)
    precision = _safe_div(true_positives, true_positives + false_positives)

    cluster_hits = _safe_div(len(enforced_clusters & task.target_clusters), len(task.target_clusters))
    efficiency = max(0.0, min(1.0, budget_remaining / max(task.budget, 1)))
    report_quality = 1.0 if report_submitted else 0.0

    score = (
        0.35 * discovered_coverage
        + 0.25 * precision
        + 0.20 * cluster_hits
        + 0.10 * efficiency
        + 0.10 * report_quality
    )
    score = max(0.0, min(1.0, score))

    metrics = {
        "discovered_coverage": discovered_coverage,
        "precision": precision,
        "cluster_hits": cluster_hits,
        "efficiency": efficiency,
        "report_quality": report_quality,
    }
    return score, metrics
