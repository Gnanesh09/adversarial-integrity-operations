from __future__ import annotations

from typing import Dict


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def grade_episode(
    *,
    waypoints_reached: int,
    waypoints_total: int,
    mission_completed: bool,
    landed_safely: bool,
    collisions: int,
    nofly_violations: int,
    battery_remaining: float,
    battery_capacity: float,
    budget_remaining: int,
    max_budget: int,
    avg_stability: float,
    report_submitted: bool,
    required_sensor_mode_used: bool,
    wave_completion: float,
) -> tuple[float, Dict[str, float]]:
    coverage = _clamp01(waypoints_reached / max(1, waypoints_total))
    mission_success = 1.0 if mission_completed else 0.0
    landing_quality = 1.0 if landed_safely else 0.0

    safety = _clamp01(1.0 - (0.55 * min(collisions, 2) + 0.2 * min(nofly_violations, 3)))
    energy_efficiency = _clamp01(battery_remaining / max(1.0, battery_capacity))
    budget_efficiency = _clamp01(budget_remaining / max(1, max_budget))
    stability = _clamp01(avg_stability)
    report_quality = 1.0 if report_submitted else 0.0
    sensor_compliance = 1.0 if required_sensor_mode_used else 0.0
    wave_score = _clamp01(wave_completion)

    score = (
        0.22 * coverage
        + 0.16 * mission_success
        + 0.10 * landing_quality
        + 0.15 * safety
        + 0.08 * energy_efficiency
        + 0.06 * budget_efficiency
        + 0.07 * stability
        + 0.06 * report_quality
        + 0.05 * sensor_compliance
        + 0.05 * wave_score
    )
    score = _clamp01(score)

    metrics = {
        "coverage": coverage,
        "mission_success": mission_success,
        "landing_quality": landing_quality,
        "safety": safety,
        "energy_efficiency": energy_efficiency,
        "budget_efficiency": budget_efficiency,
        "stability": stability,
        "report_quality": report_quality,
        "sensor_compliance": sensor_compliance,
        "wave_completion": wave_score,
    }
    return score, metrics
