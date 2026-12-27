"""Tests for temporal driving feature extraction."""

from __future__ import annotations

import pytest
from src.processing.feature_extractor import FeatureExtractor
from src.telemetry.mock import MockTelemetrySource
from src.telemetry.models import TelemetryFrame


@pytest.fixture
def source() -> MockTelemetrySource:
    mock = MockTelemetrySource(dt=0.1)
    mock.connect()
    return mock


def make_frame(
    source: MockTelemetrySource,
    *,
    timestamp: float | None = None,
    throttle: float | None = None,
    brake: float | None = None,
    steering: float | None = None,
    position: float | None = None,
    completed_laps: int | None = None,
) -> TelemetryFrame:
    frame = source.read_frame()

    physics_updates = {}
    if throttle is not None:
        physics_updates["gas"] = throttle
    if brake is not None:
        physics_updates["brake"] = brake
    if steering is not None:
        physics_updates["steer_angle"] = steering

    graphics_updates = {}
    if position is not None:
        graphics_updates["normalized_car_position"] = position
    if completed_laps is not None:
        graphics_updates["completed_laps"] = completed_laps

    updates = {}
    if timestamp is not None:
        updates["timestamp"] = timestamp
    if physics_updates:
        updates["physics"] = frame.physics.model_copy(
            update=physics_updates
        )
    if graphics_updates:
        updates["graphics"] = frame.graphics.model_copy(
            update=graphics_updates
        )

    return frame.model_copy(update=updates)


def test_first_sample_has_no_derivatives(
    source: MockTelemetrySource,
) -> None:
    extractor = FeatureExtractor()
    frame = make_frame(source)

    features = extractor.extract(frame)

    assert features.frame is frame
    assert features.speed_mps == pytest.approx(
        frame.physics.speed_kmh / 3.6
    )
    assert features.sample_interval_s is None
    assert features.throttle_rate_per_s is None
    assert features.brake_rate_per_s is None
    assert features.steering_rate_per_s is None
    assert features.lap_position_rate_per_s is None


def test_derivatives_use_actual_timestamp_interval(
    source: MockTelemetrySource,
) -> None:
    extractor = FeatureExtractor()

    first = make_frame(
        source,
        timestamp=1.0,
        throttle=0.2,
        brake=0.1,
        steering=2.0,
    )
    second = make_frame(
        source,
        timestamp=1.25,
        throttle=0.7,
        brake=0.6,
        steering=5.0,
    )

    extractor.extract(first)
    features = extractor.extract(second)

    assert features.sample_interval_s == pytest.approx(0.25)
    assert features.throttle_rate_per_s == pytest.approx(2.0)
    assert features.brake_rate_per_s == pytest.approx(2.0)
    assert features.steering_rate_per_s == pytest.approx(12.0)


def test_lap_position_rate_across_finish_line(
    source: MockTelemetrySource,
) -> None:
    extractor = FeatureExtractor()

    first = make_frame(
        source,
        timestamp=1.0,
        position=0.99,
        completed_laps=0,
    )
    second = make_frame(
        source,
        timestamp=1.1,
        position=0.01,
        completed_laps=1,
    )

    extractor.extract(first)
    features = extractor.extract(second)

    assert features.lap_position_rate_per_s == pytest.approx(0.2)


def test_position_reset_without_lap_increment_is_invalid(
    source: MockTelemetrySource,
) -> None:
    extractor = FeatureExtractor()

    first = make_frame(
        source,
        timestamp=1.0,
        position=0.8,
        completed_laps=0,
    )
    second = make_frame(
        source,
        timestamp=1.1,
        position=0.1,
        completed_laps=0,
    )

    extractor.extract(first)
    features = extractor.extract(second)

    assert features.lap_position_rate_per_s is None
    assert features.throttle_rate_per_s is not None


def test_non_increasing_timestamp_is_rejected_without_state_change(
    source: MockTelemetrySource,
) -> None:
    extractor = FeatureExtractor()

    first = make_frame(source, timestamp=1.0, throttle=0.2)
    duplicate = make_frame(source, timestamp=1.0, throttle=0.9)
    third = make_frame(source, timestamp=1.2, throttle=0.6)

    extractor.extract(first)

    with pytest.raises(ValueError, match="timestamp must increase"):
        extractor.extract(duplicate)

    features = extractor.extract(third)

    assert features.throttle_rate_per_s == pytest.approx(2.0)


def test_reset_clears_previous_sample(
    source: MockTelemetrySource,
) -> None:
    extractor = FeatureExtractor()

    extractor.extract(make_frame(source, timestamp=1.0))
    extractor.reset()

    features = extractor.extract(
        make_frame(source, timestamp=0.0)
    )

    assert features.sample_interval_s is None
    assert features.throttle_rate_per_s is None


def test_non_finite_timestamp_is_rejected(
    source: MockTelemetrySource,
) -> None:
    extractor = FeatureExtractor()
    frame = make_frame(source, timestamp=float("nan"))

    with pytest.raises(ValueError, match="timestamp must be finite"):
        extractor.extract(frame)
