from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


TaskName = Literal[
    "easy_single_cluster",
    "medium_scam_funnel",
    "hard_adaptive_campaign",
]


class IntegrityAction(BaseModel):
    action_type: Literal[
        "inspect_node",
        "expand_neighbors",
        "request_signal",
        "label_cluster",
        "set_cluster_confidence",
        "request_intel_share",
        "enforce_node",
        "enforce_cluster",
        "submit_report",
    ]
    node_id: Optional[str] = None
    cluster_id: Optional[str] = None
    signal_type: Optional[str] = None
    label: Optional[str] = None
    depth: int = 1
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class IntegrityObservation(BaseModel):
    task_name: TaskName
    difficulty: Literal["easy", "medium", "hard"]
    scenario: str
    step_count: int
    max_steps: int
    budget_remaining: int
    current_wave: int
    max_waves: int
    discovered_nodes: List[Dict[str, Any]]
    discovered_edges: List[List[str]]
    discovered_signals: Dict[str, Dict[str, float]]
    suspected_clusters: Dict[str, str]
    cluster_confidence: Dict[str, float]
    intel_shared_clusters: List[str]
    enforced_nodes: List[str]
    enforced_clusters: List[str]
    pending_objectives: List[str]
    last_action_error: Optional[str] = None


class IntegrityReward(BaseModel):
    total: float = Field(ge=0.0, le=1.0)
    discovery_gain: float = Field(ge=0.0, le=1.0)
    precision_bonus: float = Field(ge=0.0, le=1.0)
    intel_bonus: float = Field(ge=0.0, le=1.0)
    confidence_bonus: float = Field(ge=0.0, le=1.0)
    budget_penalty: float = Field(ge=0.0, le=1.0)
    invalid_penalty: float = Field(ge=0.0, le=1.0)
    completion_bonus: float = Field(ge=0.0, le=1.0)


class IntegrityState(BaseModel):
    episode_id: str
    task_name: TaskName
    step_count: int
    done: bool
    max_steps: int
    budget_remaining: int
    current_wave: int
    max_waves: int
    wave2_activated: bool
    discovered_node_ids: List[str]
    enforced_nodes: List[str]
    enforced_clusters: List[str]
    cluster_confidence: Dict[str, float]
    intel_shared_clusters: List[str]
    report_submitted: bool
    cumulative_reward: float
    final_score: float


class StepResult(BaseModel):
    observation: IntegrityObservation
    reward: float = Field(ge=0.0, le=1.0)
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)
