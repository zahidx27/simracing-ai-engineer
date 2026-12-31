
"""Geometric features derived from an Assetto Corsa AI racing line."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass

from src.knowledge.ai_line import AILine


@dataclass(frozen=True, slots=True)
class TrackGeometryPoint:
    """Geometric properties at one AI-line waypoint."""

    index: int
    distance_m: float
    x: float
    elevation_m: float
    z: float
    heading_rad: float
    curvature_per_m: float
    elevation_gradient: float
    width_left_m: float
    width_right_m: float
    ai_distance_m: float | None

    @property
    def width_total_m(self) -> float:
        return self.width_left_m + self.width_right_m


@dataclass(frozen=True, slots=True)
class TrackGeometry:
    """Derived geometry for one closed racing line."""

    points: tuple[TrackGeometryPoint, ...]
    length_m: float

    @property
    def waypoint_count(self) -> int:
        return len(self.points)

    def at_progress(self, lap_pos: float) -> TrackGeometryPoint:
        """Interpolate track geometry at normalized lap progress."""
        if not math.isfinite(lap_pos) or not 0.0 <= lap_pos < 1.0:
            raise ValueError("lap_pos must be finite and in [0, 1)")

        if not self.points:
            raise ValueError("track geometry contains no points")

        target_distance = lap_pos * self.length_m

        right_index = bisect_right(
            self.points,
            target_distance,
            key=lambda point: point.distance_m,
        )

        left = self.points[right_index - 1] if right_index else self.points[0]

        if right_index == len(self.points):
            right = self.points[0]
            right_distance = self.length_m
        else:
            right = self.points[right_index]
            right_distance = right.distance_m

        segment_length = right_distance - left.distance_m
        fraction = (
            (target_distance - left.distance_m) / segment_length
            if segment_length > 0.0
            else 0.0
        )

        def lerp(a: float, b: float) -> float:
            return a + (b - a) * fraction

        heading_delta = math.atan2(
            math.sin(right.heading_rad - left.heading_rad),
            math.cos(right.heading_rad - left.heading_rad),
        )
        heading = left.heading_rad + fraction * heading_delta
        heading = math.atan2(math.sin(heading), math.cos(heading))

        return TrackGeometryPoint(
            index=left.index,
            distance_m=target_distance,
            ai_distance_m=None,
            x=lerp(left.x, right.x),
            elevation_m=lerp(left.elevation_m, right.elevation_m),
            z=lerp(left.z, right.z),
            heading_rad=heading,
            curvature_per_m=lerp(
                left.curvature_per_m, right.curvature_per_m
            ),
            elevation_gradient=lerp(
                left.elevation_gradient, right.elevation_gradient
            ),
            width_left_m=lerp(left.width_left_m, right.width_left_m),
            width_right_m=lerp(left.width_right_m, right.width_right_m),
        )


def _horizontal_distance(a, b) -> float:
    return math.hypot(b.x - a.x, b.z - a.z)


def derive_track_geometry(line: AILine) -> TrackGeometry:
    """Derive heading, signed curvature, elevation and width.

    Coordinate convention:
      X/Z: horizontal track plane
      Y: elevation

    Positive curvature means a counter-clockwise turn in the X/Z plane.
    All calculations use cyclic neighbours to handle the lap seam.
    """
    waypoints = line.waypoints
    count = len(waypoints)

    if count < 3:
        raise ValueError("at least three waypoints are required")

    # Horizontal segment lengths, including the final-to-first segment.
    segment_lengths = tuple(
        _horizontal_distance(waypoints[i], waypoints[(i + 1) % count])
        for i in range(count)
    )

    if any(length <= 1e-9 for length in segment_lengths):
        raise ValueError("AI line contains duplicate consecutive positions")

    track_length = sum(segment_lengths)
    cumulative_distances = [0.0]

    for length in segment_lengths[:-1]:
        cumulative_distances.append(
            cumulative_distances[-1] + length
        )
    points: list[TrackGeometryPoint] = []

    for i, current in enumerate(waypoints):
        previous = waypoints[(i - 1) % count]
        following = waypoints[(i + 1) % count]

        ds_previous = segment_lengths[(i - 1) % count]
        ds_next = segment_lengths[i]

        # Tangent direction, using the two neighbouring waypoints.
        dx = following.x - previous.x
        dz = following.z - previous.z
        heading = math.atan2(dz, dx)

        # Signed curvature from the circumcircle through three points.
        ax = current.x - previous.x
        az = current.z - previous.z
        bx = following.x - current.x
        bz = following.z - current.z

        cross = ax * bz - az * bx
        curvature = (
            2.0 * cross
            / (
                ds_previous
                * ds_next
                * _horizontal_distance(previous, following)
            )
            if _horizontal_distance(previous, following) > 1e-9
            else 0.0
        )

        # Elevation gradient along horizontal distance.
        elevation_gradient = (
            following.y - previous.y
        ) / (ds_previous + ds_next)

        points.append(
            TrackGeometryPoint(
                index=i,
                distance_m=cumulative_distances[i],
                ai_distance_m=current.distance,
                x=current.x,
                elevation_m=current.y,
                z=current.z,
                heading_rad=heading,
                curvature_per_m=curvature,
                elevation_gradient=elevation_gradient,
                width_left_m=current.side_left,
                width_right_m=current.side_right,
            )
        )

    return TrackGeometry(
        points=tuple(points),
        length_m=track_length,
    )

