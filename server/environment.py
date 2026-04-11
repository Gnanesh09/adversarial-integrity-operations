from __future__ import annotations

import uuid
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from graders import grade_episode
from models import IntegrityAction, IntegrityObservation, IntegrityState, TaskName
from tasks import TASKS, Node, TaskSpec


class AdversarialIntegrityEnvironment:
    def __init__(self, task_name: TaskName = "easy_single_cluster") -> None:
        self._task_name = task_name
        self._task: TaskSpec = TASKS[task_name]
        self._episode_id = ""
        self._done = False
        self._step_count = 0
        self._budget_remaining = 0
        self._cumulative_reward = 0.0
        self._final_score = 0.0
        self._last_action_error: Optional[str] = None

        self._nodes: Dict[str, Node] = {}
        self._edges: List[Tuple[str, str]] = []
        self._signals: Dict[str, Dict[str, float]] = {}

        self._base_target_nodes: Set[str] = set()
        self._base_target_clusters: Set[str] = set()
        self._base_required_intel: Set[str] = set()

        self._active_target_nodes: Set[str] = set()
        self._active_target_clusters: Set[str] = set()
        self._active_required_intel: Set[str] = set()

        self._discovered_nodes: Set[str] = set()
        self._discovered_edges: Set[Tuple[str, str]] = set()
        self._discovered_signals: Dict[str, Dict[str, float]] = {}
        self._suspected_clusters: Dict[str, str] = {}
        self._cluster_confidence: Dict[str, float] = {}
        self._intel_shared_clusters: Set[str] = set()
        self._enforced_nodes: Set[str] = set()
        self._enforced_clusters: Set[str] = set()
        self._report_submitted = False
        self._action_counts: Dict[str, int] = defaultdict(int)

        self._current_wave = 1
        self._max_waves = 1
        self._wave2_activated = False

        self.reset(task_name)

    def reset(self, task_name: Optional[TaskName] = None) -> IntegrityObservation:
        if task_name is not None:
            self._task_name = task_name
            self._task = TASKS[task_name]

        self._episode_id = str(uuid.uuid4())
        self._done = False
        self._step_count = 0
        self._budget_remaining = self._task.budget
        self._cumulative_reward = 0.0
        self._final_score = 0.0
        self._last_action_error = None

        self._nodes = dict(self._task.nodes)
        self._edges = list(self._task.edges)
        self._signals = {k: dict(v) for k, v in self._task.signal_strength.items()}

        self._base_target_nodes = set(self._task.target_malicious_nodes)
        self._base_target_clusters = set(self._task.target_clusters)
        self._base_required_intel = set(self._task.required_intel_share_clusters)

        self._active_target_nodes = set(self._base_target_nodes)
        self._active_target_clusters = set(self._base_target_clusters)
        self._active_required_intel = set(self._base_required_intel)

        self._discovered_nodes = set(self._task.initial_visible)
        self._discovered_edges = set()
        self._discovered_signals = {}
        self._suspected_clusters = {}
        self._cluster_confidence = {}
        self._intel_shared_clusters = set()
        self._enforced_nodes = set()
        self._enforced_clusters = set()
        self._report_submitted = False
        self._action_counts = defaultdict(int)

        self._current_wave = 1
        self._max_waves = 2 if self._task.adaptive_wave else 1
        self._wave2_activated = False

        self._refresh_discovered_edges()
        return self._build_observation()

    def step(self, action: IntegrityAction) -> tuple[IntegrityObservation, float, bool, Dict[str, object]]:
        if self._done:
            return self._build_observation(), 0.0, True, {"error": "episode already done"}

        before_score, before_metrics = self._current_score()
        self._step_count += 1
        self._action_counts[action.action_type] += 1

        err = self._apply_action(action)
        self._last_action_error = err

        after_score, metrics = self._current_score()

        discovery_gain = max(0.0, after_score - before_score)
        precision_bonus = 0.02 if metrics.get("precision", 0.0) >= 0.8 and self._enforced_nodes else 0.0
        intel_bonus = max(0.0, metrics.get("intel_coverage", 0.0) - before_metrics.get("intel_coverage", 0.0)) * 0.08
        confidence_bonus = max(
            0.0,
            metrics.get("confidence_quality", 0.0) - before_metrics.get("confidence_quality", 0.0),
        ) * 0.06

        budget_penalty = 0.02 if self._budget_remaining <= 2 else 0.0
        invalid_penalty = 0.08 if err else 0.0
        repeat_penalty = 0.03 if self._action_counts[action.action_type] > 6 else 0.0

        timeliness_bonus = 0.0
        if metrics.get("cluster_hits", 0.0) > before_metrics.get("cluster_hits", 0.0):
            if self._step_count <= max(2, self._task.max_steps // 2):
                timeliness_bonus = 0.03

        completion_bonus = 0.0
        done_by_steps = self._step_count >= self._task.max_steps
        submitted = action.action_type == "submit_report"
        if submitted or done_by_steps or self._budget_remaining <= 0:
            self._done = True
            self._final_score = after_score
            completion_bonus = 0.25 * after_score

        reward = (
            discovery_gain
            + precision_bonus
            + intel_bonus
            + confidence_bonus
            + timeliness_bonus
            + completion_bonus
            - budget_penalty
            - invalid_penalty
            - repeat_penalty
        )
        reward = max(0.0, min(1.0, reward))
        self._cumulative_reward = max(0.0, min(1.0, self._cumulative_reward + reward))

        obs = self._build_observation()
        info = {
            "task_name": self._task_name,
            "difficulty": self._task.difficulty,
            "submission_score": self._final_score if self._done else after_score,
            "metrics": metrics,
            "budget_remaining": self._budget_remaining,
            "last_action_error": self._last_action_error,
            "current_wave": self._current_wave,
        }
        return obs, reward, self._done, info

    def state(self) -> IntegrityState:
        return IntegrityState(
            episode_id=self._episode_id,
            task_name=self._task_name,
            step_count=self._step_count,
            done=self._done,
            max_steps=self._task.max_steps,
            budget_remaining=self._budget_remaining,
            current_wave=self._current_wave,
            max_waves=self._max_waves,
            wave2_activated=self._wave2_activated,
            discovered_node_ids=sorted(self._discovered_nodes),
            enforced_nodes=sorted(self._enforced_nodes),
            enforced_clusters=sorted(self._enforced_clusters),
            cluster_confidence=self._cluster_confidence,
            intel_shared_clusters=sorted(self._intel_shared_clusters),
            report_submitted=self._report_submitted,
            cumulative_reward=self._cumulative_reward,
            final_score=self._final_score,
        )

    def _apply_action(self, action: IntegrityAction) -> Optional[str]:
        if self._budget_remaining <= 0:
            return "budget exhausted"

        if action.action_type == "inspect_node":
            if not action.node_id or action.node_id not in self._nodes:
                return "invalid or missing node_id"
            self._budget_remaining -= 1
            self._discovered_nodes.add(action.node_id)
            self._refresh_discovered_edges()
            return None

        if action.action_type == "expand_neighbors":
            if not action.node_id or action.node_id not in self._nodes:
                return "invalid or missing node_id"
            if action.node_id not in self._discovered_nodes:
                return "node not discovered yet"
            depth = max(1, min(3, action.depth))
            self._budget_remaining -= depth
            frontier = {action.node_id}
            visited = {action.node_id}
            for _ in range(depth):
                next_frontier: Set[str] = set()
                for left, right in self._edges:
                    if left in frontier and right not in visited:
                        next_frontier.add(right)
                    if right in frontier and left not in visited:
                        next_frontier.add(left)
                visited |= next_frontier
                frontier = next_frontier
            self._discovered_nodes |= visited
            self._refresh_discovered_edges()
            return None

        if action.action_type == "request_signal":
            if not action.node_id or action.node_id not in self._nodes:
                return "invalid or missing node_id"
            if action.node_id not in self._discovered_nodes:
                return "node not discovered yet"
            signal = (action.signal_type or "device_overlap").strip().lower()
            if signal not in {"device_overlap", "ip_risk", "payment_link_reuse"}:
                return "invalid signal_type"
            self._budget_remaining -= 1
            self._discovered_signals.setdefault(action.node_id, {})[signal] = self._signals[action.node_id][signal]
            return None

        if action.action_type == "label_cluster":
            cluster = _norm_cluster(action.cluster_id)
            if not cluster:
                return "missing cluster_id"
            label = (action.label or "").strip().lower()
            if label not in {"benign", "suspicious", "cib"}:
                return "invalid label"
            self._budget_remaining -= 1
            self._suspected_clusters[cluster] = label
            return None

        if action.action_type == "set_cluster_confidence":
            cluster = _norm_cluster(action.cluster_id)
            if not cluster:
                return "missing cluster_id"
            if action.confidence is None:
                return "missing confidence"
            self._budget_remaining -= 1
            self._cluster_confidence[cluster] = float(max(0.0, min(1.0, action.confidence)))
            return None

        if action.action_type == "request_intel_share":
            cluster = _norm_cluster(action.cluster_id)
            if not cluster:
                return "missing cluster_id"
            self._budget_remaining -= 1
            self._intel_shared_clusters.add(cluster)
            return None

        if action.action_type == "enforce_node":
            if not action.node_id or action.node_id not in self._nodes:
                return "invalid or missing node_id"
            if action.node_id not in self._discovered_nodes:
                return "cannot enforce undiscovered node"
            self._budget_remaining -= 2
            self._enforced_nodes.add(action.node_id)
            return None

        if action.action_type == "enforce_cluster":
            cluster = _norm_cluster(action.cluster_id)
            if not cluster:
                return "missing cluster_id"

            existing_clusters = {node.cluster_id for node in self._nodes.values()}
            if cluster not in existing_clusters:
                return f"unknown cluster_id: {cluster}"

            discovered_in_cluster = any(
                node_id in self._discovered_nodes and node.cluster_id == cluster
                for node_id, node in self._nodes.items()
            )
            if not discovered_in_cluster:
                self._budget_remaining -= 1
                return f"cluster {cluster} has no discovered nodes; gather evidence before enforcement"

            if cluster in self._active_required_intel and cluster not in self._intel_shared_clusters:
                self._budget_remaining -= 1
                return f"intel share required before enforcing {cluster}"

            confidence = self._cluster_confidence.get(cluster)
            if confidence is None:
                self._budget_remaining -= 1
                return f"missing confidence for {cluster}; set_cluster_confidence first"
            if confidence < self._task.min_confidence_for_enforcement:
                self._budget_remaining -= 1
                return (
                    f"confidence too low for enforcement: {confidence:.2f} < "
                    f"{self._task.min_confidence_for_enforcement:.2f}"
                )

            self._budget_remaining -= 3
            self._enforced_clusters.add(cluster)
            for node_id, node in self._nodes.items():
                if node.cluster_id == cluster:
                    self._enforced_nodes.add(node_id)

            if self._task.adaptive_wave and not self._wave2_activated and cluster in {"C1", "C3"}:
                self._activate_wave2()
            return None

        if action.action_type == "submit_report":
            self._report_submitted = True
            return None

        return "unsupported action_type"

    def _activate_wave2(self) -> None:
        if not self._task.wave2_nodes or not self._task.wave2_edges or not self._task.wave2_signal_strength:
            return

        self._wave2_activated = True
        self._current_wave = 2

        for node_id, node in self._task.wave2_nodes.items():
            self._nodes[node_id] = node
        self._edges.extend(self._task.wave2_edges)
        for node_id, signals in self._task.wave2_signal_strength.items():
            self._signals[node_id] = dict(signals)

        if self._task.wave2_target_nodes:
            self._active_target_nodes |= set(self._task.wave2_target_nodes)
        if self._task.wave2_target_clusters:
            self._active_target_clusters |= set(self._task.wave2_target_clusters)
            self._active_required_intel |= set(self._task.wave2_target_clusters)

        for left, right in self._task.wave2_edges:
            if left in self._discovered_nodes and right in self._discovered_nodes:
                self._discovered_edges.add(tuple(sorted((left, right))))

    def _refresh_discovered_edges(self) -> None:
        self._discovered_edges = set()
        for left, right in self._edges:
            if left in self._discovered_nodes and right in self._discovered_nodes:
                self._discovered_edges.add(tuple(sorted((left, right))))

    def _wave_completion(self) -> float:
        if not self._task.adaptive_wave:
            return 1.0
        if not self._wave2_activated:
            return 0.5
        if self._task.wave2_target_clusters and self._enforced_clusters.issuperset(self._task.wave2_target_clusters):
            return 1.0
        return 0.75

    def _current_score(self) -> tuple[float, Dict[str, float]]:
        return grade_episode(
            task=self._task,
            discovered_nodes=self._discovered_nodes,
            enforced_nodes=self._enforced_nodes,
            enforced_clusters=self._enforced_clusters,
            report_submitted=self._report_submitted,
            budget_remaining=self._budget_remaining,
            cluster_confidence=self._cluster_confidence,
            intel_shared_clusters=self._intel_shared_clusters,
            active_target_nodes=self._active_target_nodes,
            active_target_clusters=self._active_target_clusters,
            required_intel_share_clusters=self._active_required_intel,
            wave_completion=self._wave_completion(),
        )

    def _build_observation(self) -> IntegrityObservation:
        discovered_nodes_payload: List[Dict[str, object]] = []
        for node_id in sorted(self._discovered_nodes):
            node = self._nodes[node_id]
            discovered_nodes_payload.append(
                {
                    "node_id": node.node_id,
                    "entity_type": node.entity_type,
                    "cluster_id": node.cluster_id,
                }
            )

        pending: List[str] = []
        if len(self._discovered_nodes & self._active_target_nodes) < len(self._active_target_nodes):
            pending.append("Discover additional malicious infrastructure.")
        if not self._enforced_clusters.issuperset(self._active_target_clusters):
            pending.append("Contain target malicious clusters.")
        if not self._intel_shared_clusters.issuperset(self._active_required_intel):
            pending.append("Request intel sharing for required campaign clusters.")
        if not self._report_submitted:
            pending.append("Submit incident report before termination.")

        return IntegrityObservation(
            task_name=self._task_name,
            difficulty=self._task.difficulty,
            scenario=self._task.scenario,
            step_count=self._step_count,
            max_steps=self._task.max_steps,
            budget_remaining=max(0, self._budget_remaining),
            current_wave=self._current_wave,
            max_waves=self._max_waves,
            discovered_nodes=discovered_nodes_payload,
            discovered_edges=[list(edge) for edge in sorted(self._discovered_edges)],
            discovered_signals=self._discovered_signals,
            suspected_clusters=self._suspected_clusters,
            cluster_confidence=self._cluster_confidence,
            intel_shared_clusters=sorted(self._intel_shared_clusters),
            enforced_nodes=sorted(self._enforced_nodes),
            enforced_clusters=sorted(self._enforced_clusters),
            pending_objectives=pending,
            last_action_error=self._last_action_error,
        )


def _norm_cluster(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip().upper()
    return cleaned or None
