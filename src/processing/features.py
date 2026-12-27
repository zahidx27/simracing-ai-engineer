"""Immutable derived driving features for one telemetry sample."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from src.telemetry.models import TelemetryFrame


class DrivingFeatures(BaseModel):
    """Raw telemetry reference and derived temporal features.

    Steering values retain the simulator's native unit. Its unit must be
    validated against live telemetry before interpreting steering rates.
    """

    model_config = ConfigDict(frozen=True)

    frame: TelemetryFrame

    speed_mps: float

    sample_interval_s: float | None = None

    throttle: float
    brake: float
    steering: float

    throttle_rate_per_s: float | None = None
    brake_rate_per_s: float | None = None
    steering_rate_per_s: float | None = None

    lap_position_rate_per_s: float | None = None
