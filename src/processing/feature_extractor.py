"""Temporal feature extraction from consecutive telemetry frames."""

from __future__ import annotations

import math

from src.processing.features import DrivingFeatures
from src.telemetry.models import TelemetryFrame


class FeatureExtractor:
    """Calculate temporal driving features from consecutive telemetry frames.

    Derivatives use the actual difference between frame timestamps rather
    than assuming a fixed telemetry sampling frequency.

    The first sample has no derivatives. Non-increasing or non-finite
    timestamps are rejected without modifying the previous valid sample.
    """

    def __init__(self) -> None:
        self._previous: TelemetryFrame | None = None

    def reset(self) -> None:
        """Clear temporal state, for example when starting a new session."""
        self._previous = None

    def extract(self, frame: TelemetryFrame) -> DrivingFeatures:
        """Extract features for one frame."""
        physics = frame.physics
        position = frame.graphics.normalized_car_position

        if not math.isfinite(frame.timestamp):
            raise ValueError("frame timestamp must be finite")

        if not math.isfinite(position):
            raise ValueError("normalized car position must be finite")

        previous = self._previous

        if previous is None:
            features = DrivingFeatures(
                frame=frame,
                speed_mps=physics.speed_kmh / 3.6,
                throttle=physics.gas,
                brake=physics.brake,
                steering=physics.steer_angle,
            )
            self._previous = frame
            return features

        dt = frame.timestamp - previous.timestamp
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(
                f"frame timestamp must increase; received interval {dt}"
            )

        previous_physics = previous.physics

        position_delta = self._position_delta(previous, frame)

        features = DrivingFeatures(
            frame=frame,
            speed_mps=physics.speed_kmh / 3.6,
            sample_interval_s=dt,
            throttle=physics.gas,
            brake=physics.brake,
            steering=physics.steer_angle,
            throttle_rate_per_s=(
                physics.gas - previous_physics.gas
            ) / dt,
            brake_rate_per_s=(
                physics.brake - previous_physics.brake
            ) / dt,
            steering_rate_per_s=(
                physics.steer_angle - previous_physics.steer_angle
            ) / dt,
            lap_position_rate_per_s=(
                position_delta / dt
                if position_delta is not None
                else None
            ),
        )

        self._previous = frame
        return features

    @staticmethod
    def _position_delta(
        previous: TelemetryFrame,
        current: TelemetryFrame,
    ) -> float | None:
        """Calculate normalized position delta, accounting for lap wrap.

        A position reset without a corresponding completed-lap increment
        is treated as a discontinuity, not as reverse track movement.
        """
        previous_position = previous.graphics.normalized_car_position
        current_position = current.graphics.normalized_car_position

        previous_laps = previous.graphics.completed_laps
        current_laps = current.graphics.completed_laps

        lap_delta = current_laps - previous_laps

        if lap_delta == 0:
            if current_position < previous_position:
                return None
            return current_position - previous_position

        if (
            lap_delta == 1
            and current_position < previous_position
        ):
            return (1.0 - previous_position) + current_position

        return None
