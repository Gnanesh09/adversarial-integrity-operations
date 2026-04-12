from __future__ import annotations

import math
import uuid
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from graders import grade_episode
from models import (
    DroneAction,
    DroneObservation,
    DroneState,
    DroneTrainingStats,
    SensorMode,
    TaskName,
)
from tasks import CylinderZone, TASKS, SphereObstacle, TaskSpec, Vec3, Waypoint


class DroneRLEnvironment:
    def __init__(self, task_name: TaskName = "easy_corridor_flight") -> None:
        self._task_name = task_name
        self._task: TaskSpec = TASKS[task_name]

        self._episode_id = ""
        self._done = False
        self._step_count = 0
        self._sim_time_s = 0.0
        self._budget_remaining = 0
        self._battery_remaining = 0.0

        self._position = Vec3(0.0, 0.0, 0.0)
        self._velocity = Vec3(0.0, 0.0, 0.0)
        self._orientation = Vec3(0.0, 0.0, 0.0)
        self._sensor_mode: SensorMode = "vision"

        self._waypoints: List[Waypoint] = []
        self._active_waypoint_index = 0
        self._waypoints_reached = 0

        self._collision = False
        self._collision_events = 0
        self._critical_failure = False
        self._nofly_violations = 0
        self._report_submitted = False
        self._last_action_error: Optional[str] = None
        self._alerts: List[str] = []
        self._action_counts: Dict[str, int] = defaultdict(int)

        self._current_wave = 1
        self._max_waves = 1
        self._wave2_activated = False
        self._gps_spoofed = False
        self._spoof_confidence = 1.0

        self._cumulative_reward = 0.0
        self._final_score = 0.0

        self._stability_samples: List[float] = []
        self._required_sensor_mode_used = False

        self._episodes_completed = 0
        self._successful_episodes = 0
        self._avg_score = 0.0

        self.reset(task_name)

    def reset(self, task_name: Optional[TaskName] = None) -> DroneObservation:
        if task_name is not None:
            self._task_name = task_name
            self._task = TASKS[task_name]

        self._episode_id = str(uuid.uuid4())
        self._done = False
        self._step_count = 0
        self._sim_time_s = 0.0
        self._budget_remaining = self._task.budget
        self._battery_remaining = self._task.battery_capacity

        self._position = self._task.start_position
        self._velocity = self._task.start_velocity
        self._orientation = self._task.start_orientation
        self._sensor_mode = "vision"

        self._waypoints = list(self._task.waypoints)
        self._active_waypoint_index = 0
        self._waypoints_reached = 0

        self._collision = False
        self._collision_events = 0
        self._critical_failure = False
        self._nofly_violations = 0
        self._report_submitted = False
        self._last_action_error = None
        self._alerts = []
        self._action_counts = defaultdict(int)

        self._current_wave = 1
        self._max_waves = 2 if self._task.adaptive_wave else 1
        self._wave2_activated = False
        self._gps_spoofed = False
        self._spoof_confidence = 1.0

        self._cumulative_reward = 0.0
        self._final_score = 0.0

        self._stability_samples = []
        self._required_sensor_mode_used = False

        return self._build_observation()

    def step(self, action: DroneAction) -> tuple[DroneObservation, float, bool, Dict[str, object]]:
        if self._done:
            return self._build_observation(), 0.0, True, {"error": "episode already done"}

        before_score, before_metrics = self._current_score()
        before_distance = self._distance_to_active_waypoint()

        self._step_count += 1
        self._sim_time_s += self._task.dt
        self._action_counts[action.action_type] += 1

        error, reached_now = self._apply_action(action)
        self._last_action_error = error

        after_distance = self._distance_to_active_waypoint()
        after_score, metrics = self._current_score()

        progress_gain = 0.0
        if before_distance is not None and after_distance is not None:
            progress_gain = _clamp01((before_distance - after_distance) / 30.0)
        waypoint_bonus = min(0.24, 0.12 * reached_now)

        stability_now = self._stability_samples[-1] if self._stability_samples else 0.0
        stability_bonus = 0.03 if stability_now >= 0.72 else 0.0

        efficiency_bonus = 0.02 if metrics.get("energy_efficiency", 0.0) >= 0.20 else 0.0
        safety_penalty = 0.35 if self._collision else 0.0
        nofly_penalty = min(0.16, 0.05 * (1 if self._in_nofly_zone(self._position) else 0))
        invalid_penalty = 0.08 if error else 0.0
        repeat_penalty = 0.02 if self._action_counts[action.action_type] > 10 else 0.0

        completion_bonus = 0.0
        if action.action_type == "submit_report":
            self._report_submitted = True
            self._done = True
        elif self._critical_failure or self._battery_remaining <= 0.0 or self._step_count >= self._task.max_steps:
            self._done = True

        if self._done:
            self._final_score = after_score
            completion_bonus = 0.2 * after_score
            self._update_training_stats(after_score)

        reward = (
            progress_gain
            + waypoint_bonus
            + stability_bonus
            + efficiency_bonus
            + completion_bonus
            - safety_penalty
            - nofly_penalty
            - invalid_penalty
            - repeat_penalty
        )
        reward = _clamp01(reward)
        self._cumulative_reward = _clamp01(self._cumulative_reward + reward)

        observation = self._build_observation()
        info = {
            "task_name": self._task_name,
            "difficulty": self._task.difficulty,
            "submission_score": self._final_score if self._done else after_score,
            "metrics": metrics,
            "budget_remaining": self._budget_remaining,
            "last_action_error": self._last_action_error,
            "current_wave": self._current_wave,
            "reward_breakdown": {
                "progress_gain": round(progress_gain, 4),
                "waypoint_bonus": round(waypoint_bonus, 4),
                "stability_bonus": round(stability_bonus, 4),
                "efficiency_bonus": round(efficiency_bonus, 4),
                "safety_penalty": round(safety_penalty, 4),
                "nofly_penalty": round(nofly_penalty, 4),
                "invalid_penalty": round(invalid_penalty, 4),
            },
            "score_delta": round(max(0.0, after_score - before_score), 5),
            "previous_metrics": before_metrics,
            "debug": self.debug_data(),
            "training_stats": self._training_stats_model().model_dump(),
        }
        return observation, reward, self._done, info

    def state(self) -> DroneState:
        return DroneState(
            episode_id=self._episode_id,
            task_name=self._task_name,
            step_count=self._step_count,
            done=self._done,
            max_steps=self._task.max_steps,
            sim_time_s=self._sim_time_s,
            battery_remaining=round(max(0.0, self._battery_remaining), 3),
            budget_remaining=max(0, self._budget_remaining),
            current_wave=self._current_wave,
            max_waves=self._max_waves,
            spoof_active=self._gps_spoofed,
            position=_vec_to_dict(self._position),
            velocity=_vec_to_dict(self._velocity),
            orientation={"pitch": self._orientation.x, "roll": self._orientation.y, "yaw": self._orientation.z},
            waypoints_total=len(self._waypoints),
            waypoints_reached=self._waypoints_reached,
            collision=self._collision,
            nofly_violations=self._nofly_violations,
            sensor_mode=self._sensor_mode,
            report_submitted=self._report_submitted,
            cumulative_reward=self._cumulative_reward,
            final_score=self._final_score,
            training_stats=self._training_stats_model(),
        )


    def debug_data(self) -> Dict[str, object]:
        return {
            "world_bounds": {
                "x": self._task.world_bounds.x,
                "y": self._task.world_bounds.y,
                "z": self._task.world_bounds.z,
            },
            "nofly_zones": [
                {
                    "center_x": z.center_x,
                    "center_y": z.center_y,
                    "radius": z.radius,
                    "z_min": z.z_min,
                    "z_max": z.z_max,
                }
                for z in self._task.nofly_zones
            ],
            "obstacles": [
                {
                    "x": o.center.x,
                    "y": o.center.y,
                    "z": o.center.z,
                    "radius": o.radius,
                }
                for o in self._task.obstacles
            ],
        }

    def _apply_action(self, action: DroneAction) -> tuple[Optional[str], int]:
        if self._budget_remaining <= 0:
            return "budget exhausted", 0

        error: Optional[str] = None
        reached_now = 0

        if action.action_type == "set_sensor_mode":
            if action.sensor_mode not in {"vision", "lidar", "rf"}:
                return "invalid sensor_mode", 0
            self._sensor_mode = action.sensor_mode
            self._budget_remaining -= 1

        elif action.action_type == "set_waypoint_target":
            if action.target_x is None or action.target_y is None or action.target_z is None:
                return "missing waypoint target coordinates", 0
            target = Waypoint(
                x=float(action.target_x),
                y=float(action.target_y),
                z=float(max(2.0, min(self._task.world_bounds.z - 2.0, action.target_z))),
                radius=4.0,
            )
            self._waypoints.insert(self._active_waypoint_index, target)
            self._budget_remaining -= 2

        elif action.action_type == "ack_alert":
            if self._alerts:
                self._alerts = []
            self._budget_remaining -= 1

        elif action.action_type == "emergency_land":
            self._budget_remaining -= 2
            reached_now = self._physics_tick(throttle=-0.9, pitch=0.0, roll=0.0, yaw_rate=0.0)

        elif action.action_type == "submit_report":
            self._budget_remaining -= 1

        elif action.action_type == "direct_control":
            self._budget_remaining -= 1
            reached_now = self._physics_tick(
                throttle=float(action.throttle),
                pitch=float(action.pitch),
                roll=float(action.roll),
                yaw_rate=float(action.yaw_rate),
            )

        else:
            error = "unsupported action_type"

        if action.action_type != "direct_control" and action.action_type not in {"emergency_land", "submit_report"}:
            reached_now += self._physics_tick(throttle=0.05, pitch=0.0, roll=0.0, yaw_rate=0.0)

        self._activate_wave2_if_needed()
        self._update_spoofing_state()

        if self._sensor_mode == self._task.required_sensor_mode:
            self._required_sensor_mode_used = True

        return error, reached_now

    def _physics_tick(self, *, throttle: float, pitch: float, roll: float, yaw_rate: float) -> int:
        throttle = _clamp(throttle, -1.0, 1.0)
        pitch = _clamp(pitch, -1.0, 1.0)
        roll = _clamp(roll, -1.0, 1.0)
        yaw_rate = _clamp(yaw_rate, -1.0, 1.0)

        ax = 2.9 * pitch + 0.2 * self._task.wind.x - 0.18 * self._velocity.x
        ay = 2.9 * roll + 0.2 * self._task.wind.y - 0.18 * self._velocity.y
        # Tuned so throttle around 0.2-0.25 can maintain altitude instead of guaranteed descent.
        az = 3.8 * throttle - 0.72 + 0.16 * self._task.wind.z - 0.2 * self._velocity.z

        vx = _clamp(self._velocity.x + ax * self._task.dt, -8.0, 8.0)
        vy = _clamp(self._velocity.y + ay * self._task.dt, -8.0, 8.0)
        vz = _clamp(self._velocity.z + az * self._task.dt, -6.5, 6.5)

        x = self._position.x + vx * self._task.dt
        y = self._position.y + vy * self._task.dt
        z = self._position.z + vz * self._task.dt

        yaw = (self._orientation.z + yaw_rate * 8.0) % 360.0
        self._orientation = Vec3(pitch * 25.0, roll * 25.0, yaw)

        x, y, z, boundary_hit = self._clip_to_world(x, y, z)

        self._velocity = Vec3(vx, vy, vz)
        self._position = Vec3(x, y, z)

        if boundary_hit:
            self._velocity = Vec3(self._velocity.x * 0.25, self._velocity.y * 0.25, min(0.0, self._velocity.z))
            self._alerts.append("Boundary reached: velocity damped and course correction required.")

        if self._in_obstacle(self._position):
            impact_speed = math.sqrt(vx * vx + vy * vy + vz * vz)
            if impact_speed >= 3.0:
                self._collision = True
                self._collision_events += 1
                if impact_speed >= 5.0 or self._collision_events >= 2:
                    self._critical_failure = True
                    self._alerts.append("Critical obstacle collision detected.")
                else:
                    self._alerts.append("Obstacle collision detected: continue with caution.")
                    self._velocity = Vec3(-0.45 * self._velocity.x, -0.45 * self._velocity.y, max(0.0, -0.2 * self._velocity.z))
            else:
                # Soft contact: damp and bounce away instead of immediate episode kill.
                self._velocity = Vec3(-0.35 * self._velocity.x, -0.35 * self._velocity.y, max(0.0, -0.25 * self._velocity.z))
                self._alerts.append("Obstacle contact: low-speed bounce, recover course.")

        in_nofly = self._in_nofly_zone(self._position)
        if in_nofly:
            self._nofly_violations += 1
            self._alerts.append("No-fly zone violation.")

        stability = _clamp01(1.0 - (abs(pitch) + abs(roll) + abs(yaw_rate)) / 3.0)
        self._stability_samples.append(stability)

        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        sensor_cost = {"vision": 0.14, "lidar": 0.22, "rf": 0.30}[self._sensor_mode]
        control_effort = abs(throttle) + 0.6 * abs(pitch) + 0.6 * abs(roll) + 0.3 * abs(yaw_rate)
        drain = self._task.battery_drain_base + sensor_cost + 0.04 * speed + 0.28 * control_effort
        self._battery_remaining -= drain

        reached_now = 0
        while self._active_waypoint_index < len(self._waypoints):
            wp = self._waypoints[self._active_waypoint_index]
            if _distance3(self._position, Vec3(wp.x, wp.y, wp.z)) <= wp.radius:
                self._active_waypoint_index += 1
                self._waypoints_reached += 1
                reached_now += 1
                self._alerts.append(f"Waypoint {self._waypoints_reached} reached.")
                continue
            break

        if z <= 0.2 and abs(vz) > 2.4:
            self._collision = True
            self._critical_failure = True
            self._alerts.append("Hard ground impact.")

        return reached_now

    def _clip_to_world(self, x: float, y: float, z: float) -> tuple[float, float, float, bool]:
        hit = False
        max_x = self._task.world_bounds.x
        max_y = self._task.world_bounds.y
        max_z = self._task.world_bounds.z

        nx = x
        ny = y
        nz = z

        if nx < 0.0:
            nx = 0.0
            hit = True
        if ny < 0.0:
            ny = 0.0
            hit = True
        if nz < 0.0:
            nz = 0.0
            hit = True
        if nx > max_x:
            nx = max_x
            hit = True
        if ny > max_y:
            ny = max_y
            hit = True
        if nz > max_z:
            nz = max_z
            hit = True

        return nx, ny, nz, hit

    def _distance_to_active_waypoint(self) -> Optional[float]:
        wp = self._active_waypoint()
        if wp is None:
            return None
        return _distance3(self._position, Vec3(wp.x, wp.y, wp.z))

    def _active_waypoint(self) -> Optional[Waypoint]:
        if self._active_waypoint_index >= len(self._waypoints):
            return None
        return self._waypoints[self._active_waypoint_index]

    def _activate_wave2_if_needed(self) -> None:
        if not self._task.adaptive_wave or self._wave2_activated:
            return
        if self._step_count < self._task.wave2_trigger_step:
            return

        self._wave2_activated = True
        self._current_wave = 2
        for wp in self._task.wave2_waypoints:
            self._waypoints.append(wp)
        self._alerts.append("Adaptive wave detected: new rescue targets appeared.")

    def _update_spoofing_state(self) -> None:
        self._gps_spoofed = False
        self._spoof_confidence = 1.0

        if not self._task.adaptive_wave:
            return
        start, end = self._task.spoof_window
        if self._step_count < start or self._step_count > end:
            return

        self._gps_spoofed = True
        base_confidence = 0.40
        if self._sensor_mode == "rf":
            base_confidence = 0.82
        elif self._sensor_mode == "lidar":
            base_confidence = 0.62
        self._spoof_confidence = base_confidence
        self._alerts.append("GPS spoofing active. Switch sensor mode for integrity check.")

    def _observed_position(self) -> Vec3:
        if not self._gps_spoofed:
            return self._position

        phase = self._step_count * 0.21
        dx = 9.5 * math.sin(phase)
        dy = -8.0 * math.cos(phase)
        dz = 1.5 * math.sin(phase * 0.7)
        confidence_scale = 1.0 - self._spoof_confidence
        return Vec3(
            x=_clamp(self._position.x + dx * confidence_scale, 0.0, self._task.world_bounds.x),
            y=_clamp(self._position.y + dy * confidence_scale, 0.0, self._task.world_bounds.y),
            z=_clamp(self._position.z + dz * confidence_scale, 0.0, self._task.world_bounds.z),
        )

    def _in_nofly_zone(self, pos: Vec3) -> bool:
        return any(_inside_cylinder(pos, zone) for zone in self._task.nofly_zones)

    def _in_obstacle(self, pos: Vec3) -> bool:
        for obs in self._task.obstacles:
            if _distance3(pos, obs.center) <= obs.radius:
                return True
        return False

    def _min_obstacle_distance(self, pos: Vec3) -> float:
        if not self._task.obstacles:
            return 999.0
        return min(max(0.0, _distance3(pos, obs.center) - obs.radius) for obs in self._task.obstacles)

    def _min_nofly_distance(self, pos: Vec3) -> float:
        if not self._task.nofly_zones:
            return 999.0
        distances = []
        for zone in self._task.nofly_zones:
            horizontal = math.sqrt((pos.x - zone.center_x) ** 2 + (pos.y - zone.center_y) ** 2)
            dz = 0.0
            if pos.z < zone.z_min:
                dz = zone.z_min - pos.z
            elif pos.z > zone.z_max:
                dz = pos.z - zone.z_max
            distances.append(max(0.0, horizontal - zone.radius) + dz)
        return min(distances)

    def _mission_completed(self) -> bool:
        return self._waypoints_reached >= len(self._waypoints)

    def _landed_safely(self) -> bool:
        low_altitude = self._position.z <= 2.5
        low_speed = math.sqrt(self._velocity.x**2 + self._velocity.y**2 + self._velocity.z**2) <= 1.8
        in_zone = any(_inside_cylinder(self._position, zone) for zone in self._task.safe_landing_zones)
        return low_altitude and low_speed and in_zone and not self._collision

    def _wave_completion(self) -> float:
        if not self._task.adaptive_wave:
            return 1.0
        if not self._wave2_activated:
            return 0.5
        wave2_count = len(self._task.wave2_waypoints)
        if wave2_count == 0:
            return 1.0
        reached_wave2 = max(0, self._waypoints_reached - len(self._task.waypoints))
        return _clamp01(reached_wave2 / wave2_count)

    def _current_score(self) -> tuple[float, Dict[str, float]]:
        avg_stability = sum(self._stability_samples) / len(self._stability_samples) if self._stability_samples else 0.0
        return grade_episode(
            waypoints_reached=self._waypoints_reached,
            waypoints_total=len(self._waypoints),
            mission_completed=self._mission_completed(),
            landed_safely=self._landed_safely(),
            collisions=1 if self._collision else 0,
            nofly_violations=self._nofly_violations,
            battery_remaining=max(0.0, self._battery_remaining),
            battery_capacity=self._task.battery_capacity,
            budget_remaining=max(0, self._budget_remaining),
            max_budget=self._task.budget,
            avg_stability=avg_stability,
            report_submitted=self._report_submitted,
            required_sensor_mode_used=self._required_sensor_mode_used,
            wave_completion=self._wave_completion(),
        )

    def _pending_objectives(self) -> List[str]:
        objectives: List[str] = []
        if not self._mission_completed():
            objectives.append("Reach remaining mission waypoints.")
        if self._sensor_mode != self._task.required_sensor_mode:
            objectives.append(f"Switch to required sensor mode: {self._task.required_sensor_mode}.")
        if self._nofly_violations > 0:
            objectives.append("Avoid further no-fly zone violations.")
        if not self._report_submitted:
            objectives.append("Submit mission report before episode termination.")
        return objectives

    def _update_training_stats(self, score: float) -> None:
        self._episodes_completed += 1
        if score >= 0.75 and self._mission_completed() and not self._collision:
            self._successful_episodes += 1
        n = self._episodes_completed
        self._avg_score = ((self._avg_score * (n - 1)) + score) / n

    def _training_stats_model(self) -> DroneTrainingStats:
        success_rate = self._successful_episodes / self._episodes_completed if self._episodes_completed > 0 else 0.0
        return DroneTrainingStats(
            episodes_completed=self._episodes_completed,
            successful_episodes=self._successful_episodes,
            success_rate=round(success_rate, 4),
            average_score=round(self._avg_score, 4),
        )

    def _build_observation(self) -> DroneObservation:
        observed_pos = self._observed_position()
        wp = self._active_waypoint()

        alerts = self._alerts[-8:]
        self._alerts = []

        return DroneObservation(
            task_name=self._task_name,
            difficulty=self._task.difficulty,
            scenario=self._task.scenario,
            step_count=self._step_count,
            max_steps=self._task.max_steps,
            sim_time_s=round(self._sim_time_s, 2),
            battery_remaining=round(max(0.0, self._battery_remaining), 3),
            battery_capacity=self._task.battery_capacity,
            budget_remaining=max(0, self._budget_remaining),
            position=_vec_to_dict(observed_pos),
            velocity=_vec_to_dict(self._velocity),
            orientation={"pitch": round(self._orientation.x, 3), "roll": round(self._orientation.y, 3), "yaw": round(self._orientation.z, 3)},
            wind=_vec_to_dict(self._task.wind),
            active_waypoint=(
                {"x": wp.x, "y": wp.y, "z": wp.z, "radius": wp.radius}
                if wp is not None
                else None
            ),
            waypoints_remaining=max(0, len(self._waypoints) - self._waypoints_reached),
            waypoints_reached=self._waypoints_reached,
            obstacle_distance_min=round(self._min_obstacle_distance(self._position), 3),
            nofly_distance_min=round(self._min_nofly_distance(self._position), 3),
            in_nofly_zone=self._in_nofly_zone(self._position),
            collision=self._collision,
            gps_spoofed=self._gps_spoofed,
            spoof_confidence=round(self._spoof_confidence, 3),
            sensor_mode=self._sensor_mode,
            current_wave=self._current_wave,
            max_waves=self._max_waves,
            alerts=alerts,
            pending_objectives=self._pending_objectives(),
            last_action_error=self._last_action_error,
        )


def _distance3(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def _inside_cylinder(pos: Vec3, zone: CylinderZone) -> bool:
    horizontal = math.sqrt((pos.x - zone.center_x) ** 2 + (pos.y - zone.center_y) ** 2)
    return horizontal <= zone.radius and zone.z_min <= pos.z <= zone.z_max


def _vec_to_dict(v: Vec3) -> Dict[str, float]:
    return {"x": round(v.x, 3), "y": round(v.y, 3), "z": round(v.z, 3)}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _clamp01(value: float) -> float:
    return _clamp(value, 0.0, 1.0)
