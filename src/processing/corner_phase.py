"""Deterministic corner-phase detection from live driving features."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from src.knowledge.models import Corner, TrackInfo
from src.processing.features import DrivingFeatures


class CornerPhase(StrEnum):
    """Estimated phase of the car through a corner."""

    APPROACH = "approach"
    BRAKING = "braking"
    TURN_IN = "turn_in"
    APEX = "apex"
    EXIT = "exit"


@dataclass(frozen=True)
class CornerPhaseEvent:
    """A transition into a new phase of a corner."""

    corner: str
    phase: CornerPhase
    timestamp: float
    position: float
    speed_mps: float


class CornerPhaseDetector:
    """Track corner phases using track boundaries and telemetry signals.

    Apex detection is an estimate: it identifies the speed minimum followed
    by acceleration, not the geometric apex of the track.

    Steering-rate detection is disabled by default because Assetto Corsa's
    steering telemetry unit and scale must be calibrated first.
    """

    def __init__(
        self,
        track: TrackInfo,
        *,
        approach_distance: float = 0.04,
        brake_threshold: float = 0.10,
        deceleration_threshold_mps2: float = 1.5,
        steering_rate_threshold: float | None = None,
        apex_speed_delta_mps: float = 0.5,
    ) -> None:
        if not 0.0 < approach_distance < 0.5:
            raise ValueError("approach_distance must be between 0 and 0.5")
        if not 0.0 <= brake_threshold <= 1.0:
            raise ValueError("brake_threshold must be between 0 and 1")
        if deceleration_threshold_mps2 < 0.0:
            raise ValueError("deceleration_threshold_mps2 must be >= 0")
        if steering_rate_threshold is not None and steering_rate_threshold < 0.0:
            raise ValueError("steering_rate_threshold must be >= 0")
        if apex_speed_delta_mps <= 0.0:
            raise ValueError("apex_speed_delta_mps must be > 0")

        self._track = track
        self._approach_distance = approach_distance
        self._brake_threshold = brake_threshold
        self._deceleration_threshold = deceleration_threshold_mps2
        self._steering_rate_threshold = steering_rate_threshold
        self._apex_speed_delta = apex_speed_delta_mps

        self.reset()

    def reset(self) -> None:
        """Clear detector state, for example when a session is restarted."""
        self._corner: Corner | None = None
        self._phase: CornerPhase | None = None
        self._entered_corner = False
        self._minimum_speed: float | None = None
        self._previous_speed: float | None = None

    def process(self, features: DrivingFeatures) -> list[CornerPhaseEvent]:
        """Process one sample and return any resulting phase transitions."""
        frame = features.frame
        position = frame.graphics.normalized_car_position
        speed = features.speed_mps

        events: list[CornerPhaseEvent] = []

        if self._corner is None:
            corner = self._track.corner_at(position)

            if corner is not None:
                self._start_corner(corner, entered=True)
                events.append(self._event(features, CornerPhase.TURN_IN))
            else:
                next_corner, distance = self._next_corner(position)
                if next_corner is not None and 0.0 < distance <= self._approach_distance + 1e-9:
                    self._start_corner(next_corner, entered=False)
                    events.append(self._event(features, CornerPhase.APPROACH))

            self._previous_speed = speed
            return events

        corner = self._corner
        inside = corner.contains(position)

        if inside:
            self._entered_corner = True

        # A corner has been entered and its exit boundary has been crossed.
        if self._entered_corner and not inside:
            events.append(self._event(features, CornerPhase.EXIT))
            self._clear_corner()
            self._previous_speed = speed
            return events

        deceleration = self._deceleration(features)

        if (
            self._phase is CornerPhase.APPROACH
            and (
                features.brake >= self._brake_threshold
                or (
                    deceleration is not None
                    and deceleration <= -self._deceleration_threshold
                )
            )
        ):
            events.append(self._event(features, CornerPhase.BRAKING))

        if self._phase in (CornerPhase.APPROACH, CornerPhase.BRAKING):
            steering_rate = features.steering_rate_per_s
            steering_detected = (
                self._steering_rate_threshold is not None
                and steering_rate is not None
                and abs(steering_rate) >= self._steering_rate_threshold
            )

            if steering_detected or inside:
                events.append(self._event(features, CornerPhase.TURN_IN))

        if self._phase is CornerPhase.TURN_IN and inside:
            if self._minimum_speed is None or speed < self._minimum_speed:
                self._minimum_speed = speed
            elif speed >= self._minimum_speed + self._apex_speed_delta:
                events.append(self._event(features, CornerPhase.APEX))

        self._previous_speed = speed
        return events

    def _start_corner(self, corner: Corner, *, entered: bool) -> None:
        self._corner = corner
        self._phase = None
        self._entered_corner = entered
        self._minimum_speed = None

    def _clear_corner(self) -> None:
        self._corner = None
        self._phase = None
        self._entered_corner = False
        self._minimum_speed = None

    def _event(
        self,
        features: DrivingFeatures,
        phase: CornerPhase,
    ) -> CornerPhaseEvent:
        assert self._corner is not None

        self._phase = phase
        return CornerPhaseEvent(
            corner=self._corner.name,
            phase=phase,
            timestamp=features.frame.timestamp,
            position=features.frame.graphics.normalized_car_position,
            speed_mps=features.speed_mps,
        )

    def _deceleration(self, features: DrivingFeatures) -> float | None:
        dt = features.sample_interval_s
        if dt is None or dt <= 0.0 or self._previous_speed is None:
            return None
        return (features.speed_mps - self._previous_speed) / dt

    def _next_corner(self, position: float) -> tuple[Corner | None, float]:
        best_corner: Corner | None = None
        best_distance = 1.0

        for corner in self._track.corners:
            distance = (corner.entry - position) % 1.0
            if distance < best_distance:
                best_corner = corner
                best_distance = distance

        return best_corner, best_distance
