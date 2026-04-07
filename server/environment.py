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

        self._discovered_nodes: Set[str] = set()
        self._discovered_edges: Set[Tuple[str, str]] = set()
        self._discovered_signals: Dict[str, Dict[str, float]] = {}
        self._suspected_clusters: Dict[str, str] = {}
        self._enforced_nodes: Set[str] = set()
        self._enforced_clusters: Set[str] = set()
        self._report_submitted = False
        self._action_counts: Dict[str, int] = defaultdict(int)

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

        self._discovered_nodes = set(self._task.initial_visible)
        self._discovered_edges = set()
        self._discovered_signals = {}
        self._suspected_clusters = {}
        self._enforced_nodes = set()
        self._enforced_clusters = set()
        self._report_submitted = False
        self._action_counts = defaultdict(int)

        self._refresh_discovered_edges()
        return self._build_observation()

    def step(self, action: IntegrityAction) -> tuple[IntegrityObservation, float, bool, Dict[str, object]]:
        if self._done:
            return self._build_observation(), 0.0, True, {"error": "episode already done"}

        before_score, _ = self._current_score()
        self._step_count += 1
        self._action_counts[action.action_type] += 1

        err = self._apply_action(action)
        self._last_action_error = err

        after_score, metrics = self._current_score()

        discovery_gain = max(0.0, after_score - before_score)
        precision_bonus = 0.02 if metrics.get("precision", 0.0) >= 0.8 and self._enforced_nodes else 0.0
        budget_penalty = 0.02 if self._budget_remaining <= 2 else 0.0
        invalid_penalty = 0.08 if err else 0.0
        repeat_penalty = 0.03 if self._action_counts[action.action_type] > 6 else 0.0

        completion_bonus = 0.0
        done_by_steps = self._step_count >= self._task.max_steps
        submitted = action.action_type == "submit_report"
        if submitted or done_by_steps or self._budget_remaining <= 0:
            self._done = True
            self._final_score = after_score
            completion_bonus = 0.25 * after_score

        reward = discovery_gain + precision_bonus + completion_bonus - budget_penalty - invalid_penalty - repeat_penalty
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
            discovered_node_ids=sorted(self._discovered_nodes),
            enforced_nodes=sorted(self._enforced_nodes),
            enforced_clusters=sorted(self._enforced_clusters),
            report_submitted=self._report_submitted,
            cumulative_reward=self._cumulative_reward,
            final_score=self._final_score,
        )

    def _apply_action(self, action: IntegrityAction) -> Optional[str]:
        if self._budget_remaining <= 0:
            return "budget exhausted"

        if action.action_type == "inspect_node":
            if not action.node_id or action.node_id not in self._task.nodes:
                return "invalid or missing node_id"
            self._budget_remaining -= 1
            self._discovered_nodes.add(action.node_id)
            self._refresh_discovered_edges()
            return None

        if action.action_type == "expand_neighbors":
            if not action.node_id or action.node_id not in self._task.nodes:
                return "invalid or missing node_id"
            if action.node_id not in self._discovered_nodes:
                return "node not discovered yet"
            depth = max(1, min(3, action.depth))
            self._budget_remaining -= depth
            frontier = {action.node_id}
            visited = {action.node_id}
            for _ in range(depth):
                next_frontier: Set[str] = set()
                for left, right in self._task.edges:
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
            if not action.node_id or action.node_id not in self._task.nodes:
                return "invalid or missing node_id"
            if action.node_id not in self._discovered_nodes:
                return "node not discovered yet"
            signal = action.signal_type or "device_overlap"
            if signal not in {"device_overlap", "ip_risk", "payment_link_reuse"}:
                return "invalid signal_type"
            self._budget_remaining -= 1
            self._discovered_signals.setdefault(action.node_id, {})[signal] = self._task.signal_strength[action.node_id][signal]
            return None

        if action.action_type == "label_cluster":
            if not action.cluster_id:
                return "missing cluster_id"
            label = (action.label or "").strip().lower()
            if label not in {"benign", "suspicious", "cib"}:
                return "invalid label"
            self._budget_remaining -= 1
            self._suspected_clusters[action.cluster_id] = label
            return None

        if action.action_type == "enforce_node":
            if not action.node_id or action.node_id not in self._task.nodes:
                return "invalid or missing node_id"
            if action.node_id not in self._discovered_nodes:
                return "cannot enforce undiscovered node"
            self._budget_remaining -= 2
            self._enforced_nodes.add(action.node_id)
            return None

        if action.action_type == "enforce_cluster":
            if not action.cluster_id:
                return "missing cluster_id"
            self._budget_remaining -= 3
            self._enforced_clusters.add(action.cluster_id)
            for node_id, node in self._task.nodes.items():
                if node.cluster_id == action.cluster_id:
                    self._enforced_nodes.add(node_id)
            return None

        if action.action_type == "submit_report":
            self._report_submitted = True
            return None

        return "unsupported action_type"

    def _refresh_discovered_edges(self) -> None:
        self._discovered_edges = set()
        for left, right in self._task.edges:
            if left in self._discovered_nodes and right in self._discovered_nodes:
                edge = tuple(sorted((left, right)))
                self._discovered_edges.add(edge)

    def _current_score(self) -> tuple[float, Dict[str, float]]:
        return grade_episode(
            task=self._task,
            discovered_nodes=self._discovered_nodes,
            enforced_nodes=self._enforced_nodes,
            enforced_clusters=self._enforced_clusters,
            report_submitted=self._report_submitted,
            budget_remaining=self._budget_remaining,
        )

    def _build_observation(self) -> IntegrityObservation:
        discovered_nodes_payload: List[Dict[str, object]] = []
        for node_id in sorted(self._discovered_nodes):
            node: Node = self._task.nodes[node_id]
            discovered_nodes_payload.append(
                {
                    "node_id": node.node_id,
                    "entity_type": node.entity_type,
                    "cluster_id": node.cluster_id,
                }
            )

        observed_objectives = []
        if len(self._discovered_nodes & self._task.target_malicious_nodes) < len(self._task.target_malicious_nodes):
            observed_objectives.append("Discover additional malicious infrastructure.")
        if not self._enforced_clusters.issuperset(self._task.target_clusters):
            observed_objectives.append("Contain target malicious clusters.")
        if not self._report_submitted:
            observed_objectives.append("Submit incident report before termination.")

        return IntegrityObservation(
            task_name=self._task_name,
            difficulty=self._task.difficulty,
            scenario=self._task.scenario,
            step_count=self._step_count,
            max_steps=self._task.max_steps,
            budget_remaining=max(0, self._budget_remaining),
            discovered_nodes=discovered_nodes_payload,
            discovered_edges=[list(edge) for edge in sorted(self._discovered_edges)],
            discovered_signals=self._discovered_signals,
            suspected_clusters=self._suspected_clusters,
            enforced_nodes=sorted(self._enforced_nodes),
            enforced_clusters=sorted(self._enforced_clusters),
            pending_objectives=observed_objectives,
            last_action_error=self._last_action_error,
        )
