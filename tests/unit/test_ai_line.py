
"""Tests for Assetto Corsa version-7 AI-line parsing."""

from __future__ import annotations

import struct

import pytest

from src.knowledge.ai_line import load_ai_line, parse_ai_line


def make_ai_line(
    *,
    version: int = 7,
    detail_count: int = 2,
    bad_id: bool = False,
    trailing: bytes = b"grid-data",
) -> bytes:
    """Build a minimal valid version-7 AI-line fixture."""
    count = 2
    data = bytearray(struct.pack("<4i", version, count, 0, 0))

    for i in range(count):
        point_id = i + 10 if bad_id and i == 1 else i
        data.extend(
            struct.pack(
                "<4fi",
                float(i),
                0.0,
                float(i * 2),
                float(i * 2),
                point_id,
            )
        )

    data.extend(struct.pack("<i", detail_count))

    for _ in range(detail_count):
        values = (
            20.0,  # speed
            0.5,   # gas
            0.0,   # brake
            0.0,   # obsolete lateral G
            100.0, # radius
            5.0,   # left
            7.0,   # right
            0.0,   # camber
            1.0,   # direction
            0.0, 1.0, 0.0,  # normal
            2.0,   # segment length
            0.0, 0.0, 1.0,  # forward
            0.0,   # tag
            0.0,   # grade
        )
        data.extend(struct.pack("<18f", *values))

    data.extend(trailing)
    return bytes(data)


def test_parse_valid_ai_line() -> None:
    line = parse_ai_line(make_ai_line())

    assert line.version == 7
    assert line.waypoint_count == 2
    assert line.length_m == pytest.approx(2.0)
    assert line.grid_size == len(b"grid-data")

    first = line.waypoints[0]
    assert first.index == 0
    assert first.x == pytest.approx(0.0)
    assert first.z == pytest.approx(0.0)
    assert first.speed == pytest.approx(20.0)
    assert first.side_left == pytest.approx(5.0)
    assert first.side_right == pytest.approx(7.0)
    assert first.segment_length == pytest.approx(2.0)


def test_rejects_unsupported_version() -> None:
    with pytest.raises(ValueError, match="unsupported AI-line version"):
        parse_ai_line(make_ai_line(version=6))


def test_rejects_truncated_header() -> None:
    with pytest.raises(ValueError, match="shorter than its header"):
        parse_ai_line(b"\x00" * 8)


def test_rejects_truncated_main_block() -> None:
    with pytest.raises(ValueError, match="truncated main waypoint block"):
        parse_ai_line(struct.pack("<4i", 7, 2, 0, 0) + b"\x00" * 10)


def test_rejects_detail_count_mismatch() -> None:
    with pytest.raises(ValueError, match="waypoint/detail count mismatch"):
        parse_ai_line(make_ai_line(detail_count=1))


def test_rejects_truncated_detail_block() -> None:
    data = make_ai_line()
    with pytest.raises(ValueError, match="truncated waypoint detail block"):
        parse_ai_line(data[:-10])


def test_rejects_unexpected_waypoint_id() -> None:
    with pytest.raises(ValueError, match="unexpected waypoint ID"):
        parse_ai_line(make_ai_line(bad_id=True))


def test_rejects_non_finite_waypoint() -> None:
    data = bytearray(make_ai_line())
    # First waypoint x coordinate.
    struct.pack_into("<f", data, 16, float("nan"))

    with pytest.raises(ValueError, match="non-finite value"):
        parse_ai_line(bytes(data))


def test_load_ai_line_from_disk(tmp_path) -> None:
    path = tmp_path / "fast_lane.ai"
    path.write_bytes(make_ai_line())

    line = load_ai_line(path)

    assert line.waypoint_count == 2
    assert line.length_m == pytest.approx(2.0)

