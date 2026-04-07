from __future__ import annotations

from typing import Dict, Optional, Set, Tuple

from tasks import TaskSpec


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _confidence_quality(
    cluster_confidence: Dict[str, float],
    target_clusters: Set[str],
    benign_overconfidence: Optional[float],
) -> float:
    if not target_clusters:
        return 1.0

    expected = 0.85
    vals = []
    for cluster in sorted(target_clusters):
        c = cluster_confidence.get(cluster)
        if c is None:
            vals.append(0.0)
        else:
            vals.append(max(0.0, 1.0 - abs(c - expected)))

    quality = sum(vals) / len(vals)

    if benign_overconfidence is not None and benign_overconfidence > 0.5:
        quality = max(0.0, quality - (benign_overconfidence - 0.5))

    return quality


def grade_episode(
    task: TaskSpec,
    discovered_nodes: Set[str],
    enforced_nodes: Set[str],
    enforced_clusters: Set[str],
    report_submitted: bool,
    budget_remaining: int,
    cluster_confidence: Dict[str, float],
    intel_shared_clusters: Set[str],
    active_target_nodes: Optional[Set[str]] = None,
    active_target_clusters: Optional[Set[str]] = None,
    required_intel_share_clusters: Optional[Set[str]] = None,
    wave_completion: float = 1.0,
) -> Tuple[float, Dict[str, float]]:
    target_nodes = active_target_nodes if active_target_nodes is not None else task.target_malicious_nodes
    target_clusters = active_target_clusters if active_target_clusters is not None else task.target_clusters
    required_intel = (
        required_intel_share_clusters
        if required_intel_share_clusters is not None
        else task.required_intel_share_clusters
    )

    benign_nodes = {nid for nid, node in task.nodes.items() if not node.malicious}

    discovered_coverage = _safe_div(len(discovered_nodes & target_nodes), len(target_nodes))

    true_positives = len(enforced_nodes & target_nodes)
    false_positives = len(enforced_nodes & benign_nodes)
    precision = _safe_div(true_positives, true_positives + false_positives)

    cluster_hits = _safe_div(len(enforced_clusters & target_clusters), len(target_clusters))
    efficiency = max(0.0, min(1.0, budget_remaining / max(task.budget, 1)))
    report_quality = 1.0 if report_submitted else 0.0
    intel_coverage = _safe_div(len(intel_shared_clusters & required_intel), len(required_intel))

    benign_confidence = cluster_confidence.get("C2")
    confidence_quality = _confidence_quality(cluster_confidence, target_clusters, benign_confidence)

    score = (
        0.22 * discovered_coverage
        + 0.18 * precision
        + 0.17 * cluster_hits
        + 0.08 * efficiency
        + 0.08 * report_quality
        + 0.09 * intel_coverage
        + 0.08 * confidence_quality
        + 0.10 * max(0.0, min(1.0, wave_completion))
    )
    score = max(0.0, min(1.0, score))

    metrics = {
        "discovered_coverage": discovered_coverage,
        "precision": precision,
        "cluster_hits": cluster_hits,
        "efficiency": efficiency,
        "report_quality": report_quality,
        "intel_coverage": intel_coverage,
        "confidence_quality": confidence_quality,
        "wave_completion": max(0.0, min(1.0, wave_completion)),
    }
    return score, metrics
