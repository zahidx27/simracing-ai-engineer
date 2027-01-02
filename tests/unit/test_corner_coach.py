"""Tests for the corner coach."""

from __future__ import annotations

from src.knowledge.models import Corner, TrackInfo
from src.processing.corner_coach import CornerCoach
from src.processing.lap_trace import LapTrace
from src.processing.message_queue import MessagePriority

_TRACK = TrackInfo(
    track_id="t",
    name="T",
    corners=(
        Corner(index=1, name="T1", entry=0.1, exit=0.2),
        Corner(index=2, name="T2", entry=0.5, exit=0.6),
    ),
)


def _linear_trace(duration: float = 100.0) -> LapTrace:
    return LapTrace(1, [(p / 10.0, duration * p / 10.0, 150.0) for p in range(11)])


def test_post_corner_feedback_on_exit() -> None:
    coach = CornerCoach(_TRACK)
    coach.set_reference(_linear_trace())
    # Enter T1.
    msgs = coach.process(position=0.15, speed_kmh=100, elapsed_s=15.0, timestamp=1.0)
    assert msgs == []
    # Exit T1 â€” elapsed much longer than reference -> lost time.
    msgs = coach.process(position=0.25, speed_kmh=150, elapsed_s=30.0, timestamp=16.0)
    assert len(msgs) == 1
    assert "T1" in msgs[0].text
    assert "lost" in msgs[0].text
    assert msgs[0].expires_at == 20.0


def test_no_feedback_within_threshold() -> None:
    coach = CornerCoach(_TRACK, delta_threshold=1.0)
    coach.set_reference(_linear_trace())
    coach.process(position=0.15, speed_kmh=100, elapsed_s=15.0, timestamp=1.0)
    # Exit with a delta below threshold -> no message.
    msgs = coach.process(position=0.25, speed_kmh=150, elapsed_s=20.1, timestamp=11.1)
    assert msgs == []

def _t1_message(entry_speed: float, exit_time: float) -> str:
    """Enter T1 at t=2 s and leave at exit_time; the reference takes 10 s."""
    coach = CornerCoach(_TRACK)
    coach.set_reference(_linear_trace())  # 150 km/h everywhere
    coach.process(position=0.10, speed_kmh=entry_speed, elapsed_s=0.0, timestamp=2.0)
    msgs = coach.process(position=0.20, speed_kmh=150.0, elapsed_s=0.0, timestamp=exit_time)
    assert len(msgs) == 1
    return msgs[0].text


def test_overshooting_a_corner_suggests_braking_earlier() -> None:
    text = _t1_message(entry_speed=160.0, exit_time=12.4)
    assert "lost 0.40s" in text
    assert "10 km/h faster" in text
    assert "braking earlier" in text


def test_faster_entry_that_gains_time_is_not_criticised() -> None:
    text = _t1_message(entry_speed=160.0, exit_time=11.6)
    assert "gained 0.40s" in text
    assert "braking" not in text


def test_lost_time_at_the_same_entry_speed_does_not_blame_braking() -> None:
    text = _t1_message(entry_speed=150.0, exit_time=12.4)
    assert "lost 0.40s" in text
    assert "braking" not in text


def test_no_coaching_without_reference() -> None:
    coach = CornerCoach(_TRACK)
    msgs = coach.process(position=0.15, speed_kmh=100, elapsed_s=15.0, timestamp=1.0)
    assert msgs == []
    
def test_overshooting_a_corner_suggests_braking_earlier() -> None:
    coach = CornerCoach(_TRACK)
    coach.set_reference(_linear_trace())  # 150 km/h everywhere, 10 s through T1
    coach.process(position=0.10, speed_kmh=160.0, elapsed_s=0.0, timestamp=2.0)
    msgs = coach.process(position=0.20, speed_kmh=150.0, elapsed_s=0.0, timestamp=12.4)
    assert len(msgs) == 1
    assert "lost 0.40s" in msgs[0].text
    assert "10 km/h faster" in msgs[0].text
    assert "braking earlier" in msgs[0].text
    
def test_overshooting_a_corner_suggests_braking_earlier() -> None:
    coach = CornerCoach(_TRACK)
    coach.set_reference(_linear_trace())  # 150 km/h everywhere, 10 s through T1
    coach.process(position=0.10, speed_kmh=160.0, elapsed_s=0.0, timestamp=2.0)
    msgs = coach.process(position=0.20, speed_kmh=150.0, elapsed_s=0.0, timestamp=12.4)
    assert len(msgs) == 1
    assert "lost 0.40s" in msgs[0].text
    assert "10 km/h faster" in msgs[0].text
    assert "braking earlier" in msgs[0].text
    
def test_overshooting_a_corner_suggests_braking_earlier() -> None:
    coach = CornerCoach(_TRACK)
    coach.set_reference(_linear_trace())  # 150 km/h everywhere, 10 s through T1
    coach.process(position=0.10, speed_kmh=160.0, elapsed_s=0.0, timestamp=2.0)
    msgs = coach.process(position=0.20, speed_kmh=150.0, elapsed_s=0.0, timestamp=12.4)
    assert len(msgs) == 1
    assert "lost 0.40s" in msgs[0].text
    assert "10 km/h faster" in msgs[0].text
    assert "braking earlier" in msgs[0].text
