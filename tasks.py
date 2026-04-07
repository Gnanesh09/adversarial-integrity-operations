from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Set, Tuple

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
    required_intel_share_clusters: Set[str]
    min_confidence_for_enforcement: float
    adaptive_wave: bool = False
    wave2_nodes: Optional[Dict[str, Node]] = None
    wave2_edges: Optional[List[Tuple[str, str]]] = None
    wave2_signal_strength: Optional[Dict[str, Dict[str, float]]] = None
    wave2_target_nodes: Optional[Set[str]] = None
    wave2_target_clusters: Optional[Set[str]] = None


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


def _wave2_nodes() -> Dict[str, Node]:
    return {
        "A5": Node("A5", "account", "C4", True),
        "P3": Node("P3", "page", "C4", True),
        "D4": Node("D4", "domain", "C4", True),
        "W3": Node("W3", "wallet", "C4", True),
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


WAVE2_EDGES: List[Tuple[str, str]] = [
    ("A5", "P3"),
    ("P3", "D4"),
    ("D4", "W3"),
    ("A4", "A5"),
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


WAVE2_SIGNALS: Dict[str, Dict[str, float]] = {
    "A5": {"device_overlap": 0.92, "ip_risk": 0.90, "payment_link_reuse": 0.79},
    "P3": {"device_overlap": 0.87, "ip_risk": 0.84, "payment_link_reuse": 0.81},
    "D4": {"device_overlap": 0.80, "ip_risk": 0.91, "payment_link_reuse": 0.93},
    "W3": {"device_overlap": 0.24, "ip_risk": 0.45, "payment_link_reuse": 0.97},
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
            "Set confidence and enforce primary malicious cluster C1.",
            "Avoid enforcement on benign nodes in C2.",
        ],
        nodes=_base_nodes(),
        edges=BASE_EDGES,
        initial_visible={"A1", "P1", "A3"},
        signal_strength=SIGNALS,
        target_malicious_nodes={"A1", "A2", "P1", "D1", "W1"},
        target_clusters={"C1"},
        required_intel_share_clusters={"C1"},
        min_confidence_for_enforcement=0.70,
    ),
    "medium_scam_funnel": TaskSpec(
        name="medium_scam_funnel",
        difficulty="medium",
        scenario="Disrupt a scam funnel spanning account, page, domain, and wallet nodes under budget pressure.",
        max_steps=14,
        budget=24,
        objectives=[
            "Find complete funnel endpoints.",
            "Set confidence and enforce C1 + C3 with minimal false positives.",
            "Share intel package for both clusters.",
        ],
        nodes=_base_nodes(),
        edges=BASE_EDGES,
        initial_visible={"A1", "P1", "A4", "G1", "A3"},
        signal_strength=SIGNALS,
        target_malicious_nodes={"A1", "A2", "P1", "D1", "W1", "A4", "G1", "D3", "W2"},
        target_clusters={"C1", "C3"},
        required_intel_share_clusters={"C1", "C3"},
        min_confidence_for_enforcement=0.72,
    ),
    "hard_adaptive_campaign": TaskSpec(
        name="hard_adaptive_campaign",
        difficulty="hard",
        scenario="Contain adaptive campaign waves: after first takedown, second-wave infrastructure re-enters.",
        max_steps=20,
        budget=32,
        objectives=[
            "Neutralize initial malicious infrastructure C1 + C3.",
            "Detect and contain second-wave cluster C4.",
            "Maintain precision against benign C2 nodes and submit final report.",
        ],
        nodes=_base_nodes(),
        edges=BASE_EDGES,
        initial_visible={"A1", "A2", "P1", "A4", "A3"},
        signal_strength=SIGNALS,
        target_malicious_nodes={"A1", "A2", "P1", "D1", "W1", "A4", "G1", "D3", "W2"},
        target_clusters={"C1", "C3"},
        required_intel_share_clusters={"C1", "C3", "C4"},
        min_confidence_for_enforcement=0.75,
        adaptive_wave=True,
        wave2_nodes=_wave2_nodes(),
        wave2_edges=WAVE2_EDGES,
        wave2_signal_strength=WAVE2_SIGNALS,
        wave2_target_nodes={"A5", "P3", "D4", "W3"},
        wave2_target_clusters={"C4"},
    ),
}
