"""Tests for deterministic corner-phase detection."""

from __future__ import annotations

import pytest
from src.knowledge.models import Corner, TrackInfo
from src.processing.corner_phase import CornerPhase, CornerPhaseDetector
from src.processing.features import DrivingFeatures
from src.telemetry.mock import MockTelemetrySource

_TRACK = TrackInfo(
    track_id="test",
    name="Test Track",
    corners=(
        Corner(index=1, name="T1", entry=0.10, exit=0.20),
        Corner(index=2, name="T2", entry=0.50, exit=0.60),
    ),
)


@pytest.fixture
def source() -> MockTelemetrySource:
    mock = MockTelemetrySource(dt=0.1)
    mock.connect()
    return mock


def sample(
    source: MockTelemetrySource,
    *,
    position: float,
    speed: float,
    timestamp: float,
    brake: float = 0.0,
    steering_rate: float | None = None,
) -> DrivingFeatures:
    frame = source.read_frame()
    frame = frame.model_copy(
        update={
            "timestamp": timestamp,
            "physics": frame.physics.model_copy(
                update={
                    "speed_kmh": speed * 3.6,
                    "brake": brake,
                }
            ),
            "graphics": frame.graphics.model_copy(
                update={"normalized_car_position": position}
            ),
        }
    )

    return DrivingFeatures(
        frame=frame,
        speed_mps=speed,
        sample_interval_s=0.1,
        throttle=0.0,
        brake=brake,
        steering=0.0,
        steering_rate_per_s=steering_rate,
    )


def test_complete_corner_phase_sequence(source: MockTelemetrySource) -> None:
    detector = CornerPhaseDetector(_TRACK)

    events = detector.process(
        sample(source, position=0.06, speed=30.0, timestamp=1.0)
    )
    assert [event.phase for event in events] == [CornerPhase.APPROACH]

    events = detector.process(
        sample(source, position=0.08, speed=28.0, timestamp=1.1, brake=0.4)
    )
    assert [event.phase for event in events] == [CornerPhase.BRAKING]

    events = detector.process(
        sample(source, position=0.10, speed=25.0, timestamp=1.2)
    )
    assert [event.phase for event in events] == [CornerPhase.TURN_IN]

    detector.process(
        sample(source, position=0.14, speed=20.0, timestamp=1.3)
    )
    events = detector.process(
        sample(source, position=0.17, speed=21.0, timestamp=1.4)
    )
    assert [event.phase for event in events] == [CornerPhase.APEX]

    events = detector.process(
        sample(source, position=0.21, speed=23.0, timestamp=1.5)
    )
    assert [event.phase for event in events] == [CornerPhase.EXIT]
    assert events[0].corner == "T1"


def test_corner_crossing_start_finish_line(source: MockTelemetrySource) -> None:
    track = TrackInfo(
        track_id="wrap",
        name="Wrap Track",
        corners=(Corner(index=1, name="T1", entry=0.95, exit=0.05),),
    )
    detector = CornerPhaseDetector(track)

    events = detector.process(
        sample(source, position=0.92, speed=25.0, timestamp=1.0)
    )
    assert [event.phase for event in events] == [CornerPhase.APPROACH]

    events = detector.process(
        sample(source, position=0.96, speed=24.0, timestamp=1.1)
    )
    assert [event.phase for event in events] == [
        CornerPhase.BRAKING,
        CornerPhase.TURN_IN,
    ]

    events = detector.process(
        sample(source, position=0.06, speed=22.0, timestamp=1.2)
    )
    assert [event.phase for event in events] == [CornerPhase.EXIT]


def test_steering_rate_can_trigger_turn_in_before_entry(
    source: MockTelemetrySource,
) -> None:
    detector = CornerPhaseDetector(
        _TRACK,
        steering_rate_threshold=2.0,
    )

    detector.process(
        sample(source, position=0.06, speed=30.0, timestamp=1.0)
    )
    events = detector.process(
        sample(
            source,
            position=0.08,
            speed=29.0,
            timestamp=1.1,
            steering_rate=2.5,
        )
    )

    assert [event.phase for event in events] == [
        CornerPhase.BRAKING,
        CornerPhase.TURN_IN,
        ]


def test_apex_requires_speed_recovery(source: MockTelemetrySource) -> None:
    detector = CornerPhaseDetector(_TRACK)

    detector.process(
        sample(source, position=0.06, speed=30.0, timestamp=1.0)
    )
    detector.process(
        sample(source, position=0.10, speed=25.0, timestamp=1.1)
    )

    events = detector.process(
        sample(source, position=0.14, speed=20.0, timestamp=1.2)
    )
    assert events == []

    events = detector.process(
        sample(source, position=0.16, speed=20.2, timestamp=1.3)
    )
    assert events == []

    events = detector.process(
        sample(source, position=0.18, speed=20.6, timestamp=1.4)
    )
    assert [event.phase for event in events] == [CornerPhase.APEX]


def test_reset_discards_active_corner(source: MockTelemetrySource) -> None:
    detector = CornerPhaseDetector(_TRACK)

    detector.process(
        sample(source, position=0.06, speed=30.0, timestamp=1.0)
    )
    detector.reset()

    events = detector.process(
        sample(source, position=0.40, speed=29.0, timestamp=1.1)
    )
    assert events == []


def test_no_events_when_track_has_no_corners(
    source: MockTelemetrySource,
) -> None:
    track = TrackInfo(track_id="empty", name="Empty Track")
    detector = CornerPhaseDetector(track)

    events = detector.process(
        sample(source, position=0.5, speed=30.0, timestamp=1.0)
    )
    assert events == []


def test_invalid_thresholds_are_rejected() -> None:
    with pytest.raises(ValueError, match="approach_distance"):
        CornerPhaseDetector(_TRACK, approach_distance=0.5)

    with pytest.raises(ValueError, match="brake_threshold"):
        CornerPhaseDetector(_TRACK, brake_threshold=1.5)
