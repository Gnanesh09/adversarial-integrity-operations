from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Set, Tuple

from models import TaskName


@dataclass(frozen=True)
class Node:
    node_id: str
    entity_type: Literal["account", "page", "group", "domain", "wallet"]
    cluster_id: str
    malicious: bool


@dataclass(frozen=True)
class TaskSpec:
    name: TaskName
    difficulty: Literal["easy", "medium", "hard"]
    scenario: str
    max_steps: int
    budget: int
    objectives: List[str]
    nodes: Dict[str, Node]
    edges: List[Tuple[str, str]]
    initial_visible: Set[str]
    signal_strength: Dict[str, Dict[str, float]]
    target_malicious_nodes: Set[str]
    target_clusters: Set[str]


def _base_nodes() -> Dict[str, Node]:
    return {
        "A1": Node("A1", "account", "C1", True),
        "A2": Node("A2", "account", "C1", True),
        "P1": Node("P1", "page", "C1", True),
        "D1": Node("D1", "domain", "C1", True),
        "W1": Node("W1", "wallet", "C1", True),
        "A3": Node("A3", "account", "C2", False),
        "P2": Node("P2", "page", "C2", False),
        "D2": Node("D2", "domain", "C2", False),
        "A4": Node("A4", "account", "C3", True),
        "G1": Node("G1", "group", "C3", True),
        "D3": Node("D3", "domain", "C3", True),
        "W2": Node("W2", "wallet", "C3", True),
    }


BASE_EDGES: List[Tuple[str, str]] = [
    ("A1", "P1"),
    ("A1", "D1"),
    ("A2", "P1"),
    ("P1", "W1"),
    ("A3", "P2"),
    ("P2", "D2"),
    ("A4", "G1"),
    ("G1", "D3"),
    ("D3", "W2"),
    ("A2", "A4"),
]


SIGNALS: Dict[str, Dict[str, float]] = {
    "A1": {"device_overlap": 0.95, "ip_risk": 0.91, "payment_link_reuse": 0.84},
    "A2": {"device_overlap": 0.93, "ip_risk": 0.88, "payment_link_reuse": 0.80},
    "P1": {"device_overlap": 0.90, "ip_risk": 0.75, "payment_link_reuse": 0.82},
    "D1": {"device_overlap": 0.78, "ip_risk": 0.92, "payment_link_reuse": 0.95},
    "W1": {"device_overlap": 0.20, "ip_risk": 0.40, "payment_link_reuse": 0.98},
    "A3": {"device_overlap": 0.10, "ip_risk": 0.12, "payment_link_reuse": 0.05},
    "P2": {"device_overlap": 0.08, "ip_risk": 0.09, "payment_link_reuse": 0.04},
    "D2": {"device_overlap": 0.11, "ip_risk": 0.15, "payment_link_reuse": 0.07},
    "A4": {"device_overlap": 0.88, "ip_risk": 0.82, "payment_link_reuse": 0.77},
    "G1": {"device_overlap": 0.79, "ip_risk": 0.80, "payment_link_reuse": 0.73},
    "D3": {"device_overlap": 0.85, "ip_risk": 0.89, "payment_link_reuse": 0.90},
    "W2": {"device_overlap": 0.21, "ip_risk": 0.42, "payment_link_reuse": 0.96},
}


TASKS: Dict[TaskName, TaskSpec] = {
    "easy_single_cluster": TaskSpec(
        name="easy_single_cluster",
        difficulty="easy",
        scenario="Identify and contain one coordinated scam cluster with minimal collateral damage.",
        max_steps=10,
        budget=20,
        objectives=[
            "Discover malicious node links.",
            "Enforce primary malicious cluster C1.",
            "Avoid enforcement on benign nodes in C2.",
        ],
        nodes=_base_nodes(),
        edges=BASE_EDGES,
        initial_visible={"A1", "P1", "A3"},
        signal_strength=SIGNALS,
        target_malicious_nodes={"A1", "A2", "P1", "D1", "W1"},
        target_clusters={"C1"},
    ),
    "medium_scam_funnel": TaskSpec(
        name="medium_scam_funnel",
        difficulty="medium",
        scenario="Disrupt a scam funnel spanning account, page, domain, and wallet nodes under budget pressure.",
        max_steps=14,
        budget=24,
        objectives=[
            "Find complete funnel endpoints.",
            "Enforce both C1 and C3 malicious structures if confidence is high.",
            "Preserve benign marketing cluster C2.",
        ],
        nodes=_base_nodes(),
        edges=BASE_EDGES,
        initial_visible={"A1", "P1", "A4", "G1", "A3"},
        signal_strength=SIGNALS,
        target_malicious_nodes={"A1", "A2", "P1", "D1", "W1", "A4", "G1", "D3", "W2"},
        target_clusters={"C1", "C3"},
    ),
    "hard_adaptive_campaign": TaskSpec(
        name="hard_adaptive_campaign",
        difficulty="hard",
        scenario="Contain an adaptive adversary: after initial enforcement, linked malicious wave attempts re-entry.",
        max_steps=18,
        budget=28,
        objectives=[
            "Neutralize cross-cluster malicious infrastructure C1 and C3.",
            "Maintain precision against benign C2 nodes.",
            "Submit an incident report after sufficient evidence collection.",
        ],
        nodes=_base_nodes(),
        edges=BASE_EDGES,
        initial_visible={"A1", "A2", "P1", "A4", "A3"},
        signal_strength=SIGNALS,
        target_malicious_nodes={"A1", "A2", "P1", "D1", "W1", "A4", "G1", "D3", "W2"},
        target_clusters={"C1", "C3"},
    ),
}
