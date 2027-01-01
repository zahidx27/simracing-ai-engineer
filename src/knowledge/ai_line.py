
"""Parser for Assetto Corsa version-7 AI fast-lane files."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

_HEADER = struct.Struct("<4i")
_MAIN_RECORD = struct.Struct("<4fi")
_DETAIL_COUNT = struct.Struct("<i")
_DETAIL_RECORD = struct.Struct("<18f")

@dataclass(frozen=True, slots=True)
class AIWaypoint:
    """One waypoint from the main AI-line and detail records."""

    index: int
    x: float
    y: float
    z: float
    distance: float

    speed: float
    gas: float
    brake: float
    obsolete_lateral_g: float
    radius: float
    side_left: float
    side_right: float
    camber: float
    direction: float
    normal_x: float
    normal_y: float
    normal_z: float
    segment_length: float
    forward_x: float
    forward_y: float
    forward_z: float
    tag: float
    grade: float


@dataclass(frozen=True, slots=True)
class AILine:
    """Parsed Assetto Corsa version-7 AI line."""

    version: int
    lap_time: int
    sample_count: int
    waypoints: tuple[AIWaypoint, ...]
    grid_offset: int
    grid_size: int

    @property
    def length_m(self) -> float:
        """Cumulative distance at the final waypoint."""
        return self.waypoints[-1].distance

    @property
    def waypoint_count(self) -> int:
        return len(self.waypoints)


def parse_ai_line(data: bytes) -> AILine:
    """Parse a version-7 Assetto Corsa AI-line byte stream."""
    if len(data) < _HEADER.size:
        raise ValueError("AI-line file is shorter than its header")

    version, count, lap_time, sample_count = _HEADER.unpack_from(data)

    if version != 7:
        raise ValueError(f"unsupported AI-line version: {version}")
    if count < 2:
        raise ValueError(f"invalid waypoint count: {count}")

    main_end = _HEADER.size + count * _MAIN_RECORD.size
    if main_end + _DETAIL_COUNT.size > len(data):
        raise ValueError("truncated main waypoint block")

    detail_count = _DETAIL_COUNT.unpack_from(data, main_end)[0]
    if detail_count != count:
        raise ValueError(
            f"waypoint/detail count mismatch: {count} != {detail_count}"
        )

    detail_start = main_end + _DETAIL_COUNT.size
    grid_offset = detail_start + detail_count * _DETAIL_RECORD.size

    if grid_offset > len(data):
        raise ValueError("truncated waypoint detail block")

    waypoints: list[AIWaypoint] = []

    for index in range(count):
        main_offset = _HEADER.size + index * _MAIN_RECORD.size
        detail_offset = detail_start + index * _DETAIL_RECORD.size

        x, y, z, distance, point_id = _MAIN_RECORD.unpack_from(
            data, main_offset
        )
        values = _DETAIL_RECORD.unpack_from(data, detail_offset)

        if point_id != index:
            raise ValueError(
                f"unexpected waypoint ID at index {index}: {point_id}"
            )

        if not all(math.isfinite(v) for v in (x, y, z, distance, *values)):
            raise ValueError(f"non-finite value in waypoint {index}")

        waypoints.append(
            AIWaypoint(
                index=index,
                x=x,
                y=y,
                z=z,
                distance=distance,
                speed=values[0],
                gas=values[1],
                brake=values[2],
                obsolete_lateral_g=values[3],
                radius=values[4],
                side_left=values[5],
                side_right=values[6],
                camber=values[7],
                direction=values[8],
                normal_x=values[9],
                normal_y=values[10],
                normal_z=values[11],
                segment_length=values[12],
                forward_x=values[13],
                forward_y=values[14],
                forward_z=values[15],
                tag=values[16],
                grade=values[17],
            )
        )

    return AILine(
        version=version,
        lap_time=lap_time,
        sample_count=sample_count,
        waypoints=tuple(waypoints),
        grid_offset=grid_offset,
        grid_size=len(data) - grid_offset,
    )


def load_ai_line(path: str | Path) -> AILine:
    """Load and parse an AI-line file from disk."""
    return parse_ai_line(Path(path).read_bytes())

