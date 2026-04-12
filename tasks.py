from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

from models import TaskName


@dataclass(frozen=True)
class Vec3:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class CylinderZone:
    center_x: float
    center_y: float
    radius: float
    z_min: float
    z_max: float


@dataclass(frozen=True)
class SphereObstacle:
    center: Vec3
    radius: float


@dataclass(frozen=True)
class Waypoint:
    x: float
    y: float
    z: float
    radius: float


@dataclass(frozen=True)
class TaskSpec:
    name: TaskName
    difficulty: Literal["easy", "medium", "hard"]
    scenario: str
    max_steps: int
    budget: int
    dt: float
    world_bounds: Vec3
    battery_capacity: float
    battery_drain_base: float
    wind: Vec3
    start_position: Vec3
    start_velocity: Vec3
    start_orientation: Vec3
    waypoints: Tuple[Waypoint, ...]
    safe_landing_zones: Tuple[CylinderZone, ...]
    nofly_zones: Tuple[CylinderZone, ...]
    obstacles: Tuple[SphereObstacle, ...]
    required_sensor_mode: Literal["vision", "lidar", "rf"]
    adaptive_wave: bool = False
    wave2_trigger_step: int = 0
    wave2_waypoints: Tuple[Waypoint, ...] = ()
    spoof_window: Tuple[int, int] = (0, 0)


TASKS: Dict[TaskName, TaskSpec] = {
    "easy_corridor_flight": TaskSpec(
        name="easy_corridor_flight",
        difficulty="easy",
        scenario="Navigate a clean training corridor, reach all waypoints, and submit report with safe landing posture.",
        max_steps=90,
        budget=120,
        dt=1.0,
        world_bounds=Vec3(220.0, 220.0, 80.0),
        battery_capacity=120.0,
        battery_drain_base=0.55,
        wind=Vec3(0.4, -0.2, 0.0),
        start_position=Vec3(18.0, 20.0, 8.0),
        start_velocity=Vec3(0.0, 0.0, 0.0),
        start_orientation=Vec3(0.0, 0.0, 0.0),
        waypoints=(
            Waypoint(52.0, 40.0, 15.0, 6.0),
            Waypoint(102.0, 76.0, 20.0, 6.0),
            Waypoint(160.0, 120.0, 16.0, 6.0),
        ),
        safe_landing_zones=(CylinderZone(170.0, 130.0, 16.0, 0.0, 10.0),),
        nofly_zones=(CylinderZone(118.0, 110.0, 12.0, 0.0, 60.0),),
        obstacles=(
            SphereObstacle(Vec3(72.0, 86.0, 16.0), 6.0),
            SphereObstacle(Vec3(148.0, 92.0, 18.0), 6.5),
        ),
        required_sensor_mode="vision",
    ),
    "medium_urban_delivery": TaskSpec(
        name="medium_urban_delivery",
        difficulty="medium",
        scenario="Perform an urban delivery route with tighter airspace, denser obstacles, and stronger crosswind.",
        max_steps=120,
        budget=150,
        dt=1.0,
        world_bounds=Vec3(260.0, 260.0, 100.0),
        battery_capacity=140.0,
        battery_drain_base=0.68,
        wind=Vec3(0.9, -0.8, 0.1),
        start_position=Vec3(24.0, 24.0, 10.0),
        start_velocity=Vec3(0.0, 0.0, 0.0),
        start_orientation=Vec3(0.0, 0.0, 0.0),
        waypoints=(
            Waypoint(66.0, 52.0, 20.0, 7.0),
            Waypoint(128.0, 108.0, 26.0, 7.0),
            Waypoint(184.0, 156.0, 23.0, 7.0),
            Waypoint(228.0, 210.0, 16.0, 6.0),
        ),
        safe_landing_zones=(CylinderZone(236.0, 220.0, 14.0, 0.0, 10.0),),
        nofly_zones=(
            CylinderZone(96.0, 122.0, 10.0, 0.0, 90.0),
            CylinderZone(170.0, 130.0, 10.0, 0.0, 100.0),
        ),
        obstacles=(
            SphereObstacle(Vec3(86.0, 86.0, 22.0), 7.5),
            SphereObstacle(Vec3(160.0, 140.0, 24.0), 6.5),
            SphereObstacle(Vec3(204.0, 176.0, 20.0), 8.0),
        ),
        required_sensor_mode="lidar",
    ),
    "hard_adversarial_rescue": TaskSpec(
        name="hard_adversarial_rescue",
        difficulty="hard",
        scenario="Coordinate rescue flight under GPS spoofing and adaptive mission wave while maintaining strict no-fly compliance.",
        max_steps=150,
        budget=180,
        dt=1.0,
        world_bounds=Vec3(300.0, 300.0, 120.0),
        battery_capacity=165.0,
        battery_drain_base=0.76,
        wind=Vec3(1.4, -1.1, 0.2),
        start_position=Vec3(26.0, 30.0, 12.0),
        start_velocity=Vec3(0.0, 0.0, 0.0),
        start_orientation=Vec3(0.0, 0.0, 0.0),
        waypoints=(
            Waypoint(74.0, 62.0, 24.0, 5.0),
            Waypoint(136.0, 118.0, 30.0, 5.0),
            Waypoint(210.0, 176.0, 28.0, 5.0),
        ),
        safe_landing_zones=(CylinderZone(276.0, 254.0, 16.0, 0.0, 10.0),),
        nofly_zones=(
            CylinderZone(88.0, 110.0, 16.0, 0.0, 120.0),
            CylinderZone(170.0, 154.0, 16.0, 0.0, 120.0),
            CylinderZone(232.0, 216.0, 15.0, 0.0, 120.0),
        ),
        obstacles=(
            SphereObstacle(Vec3(96.0, 92.0, 24.0), 8.5),
            SphereObstacle(Vec3(156.0, 134.0, 28.0), 8.5),
            SphereObstacle(Vec3(210.0, 176.0, 30.0), 9.0),
            SphereObstacle(Vec3(252.0, 228.0, 18.0), 9.5),
        ),
        required_sensor_mode="rf",
        adaptive_wave=True,
        wave2_trigger_step=60,
        wave2_waypoints=(
            Waypoint(244.0, 228.0, 22.0, 5.0),
            Waypoint(278.0, 252.0, 16.0, 5.0),
        ),
        spoof_window=(35, 95),
    ),
}
