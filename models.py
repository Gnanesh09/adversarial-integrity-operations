from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


TaskName = Literal[
    "easy_corridor_flight",
    "medium_urban_delivery",
    "hard_adversarial_rescue",
]

SensorMode = Literal["vision", "lidar", "rf"]


class DroneAction(BaseModel):
    action_type: Literal[
        "direct_control",
        "set_sensor_mode",
        "set_waypoint_target",
        "ack_alert",
        "emergency_land",
        "submit_report",
    ]
    throttle: float = Field(default=0.0, ge=-1.0, le=1.0)
    pitch: float = Field(default=0.0, ge=-1.0, le=1.0)
    roll: float = Field(default=0.0, ge=-1.0, le=1.0)
    yaw_rate: float = Field(default=0.0, ge=-1.0, le=1.0)
    sensor_mode: Optional[SensorMode] = None
    target_x: Optional[float] = None
    target_y: Optional[float] = None
    target_z: Optional[float] = None


class DroneObservation(BaseModel):
    task_name: TaskName
    difficulty: Literal["easy", "medium", "hard"]
    scenario: str
    step_count: int
    max_steps: int
    sim_time_s: float
    battery_remaining: float
    battery_capacity: float
    budget_remaining: int

    position: Dict[str, float]
    velocity: Dict[str, float]
    orientation: Dict[str, float]
    wind: Dict[str, float]

    active_waypoint: Optional[Dict[str, float]] = None
    waypoints_remaining: int
    waypoints_reached: int

    obstacle_distance_min: float
    nofly_distance_min: float
    in_nofly_zone: bool
    collision: bool
    gps_spoofed: bool
    spoof_confidence: float

    sensor_mode: SensorMode
    current_wave: int
    max_waves: int
    alerts: List[str]
    pending_objectives: List[str]
    last_action_error: Optional[str] = None


class DroneReward(BaseModel):
    total: float = Field(ge=0.0, le=1.0)
    progress_gain: float = Field(ge=0.0, le=1.0)
    waypoint_bonus: float = Field(ge=0.0, le=1.0)
    stability_bonus: float = Field(ge=0.0, le=1.0)
    efficiency_bonus: float = Field(ge=0.0, le=1.0)
    safety_penalty: float = Field(ge=0.0, le=1.0)
    nofly_penalty: float = Field(ge=0.0, le=1.0)
    invalid_penalty: float = Field(ge=0.0, le=1.0)
    completion_bonus: float = Field(ge=0.0, le=1.0)


class DroneTrainingStats(BaseModel):
    episodes_completed: int = 0
    successful_episodes: int = 0
    success_rate: float = 0.0
    average_score: float = 0.0


class DroneState(BaseModel):
    episode_id: str
    task_name: TaskName
    step_count: int
    done: bool
    max_steps: int
    sim_time_s: float
    battery_remaining: float
    budget_remaining: int

    current_wave: int
    max_waves: int
    spoof_active: bool

    position: Dict[str, float]
    velocity: Dict[str, float]
    orientation: Dict[str, float]

    waypoints_total: int
    waypoints_reached: int
    collision: bool
    nofly_violations: int

    sensor_mode: SensorMode
    report_submitted: bool
    cumulative_reward: float
    final_score: float
    training_stats: DroneTrainingStats


class StepResult(BaseModel):
    observation: DroneObservation
    reward: float = Field(ge=0.0, le=1.0)
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)
