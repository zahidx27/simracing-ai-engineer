
"""Tests for AI-line track geometry derivation."""

import math

import pytest

from src.knowledge.ai_line import AIWaypoint, AILine
from src.knowledge.track_geometry import derive_track_geometry


def make_waypoint(index, x, z, distance, **kwargs):
    defaults = dict(
        y=0.0,
        speed=20.0,
        gas=0.5,
        brake=0.0,
        obsolete_lateral_g=0.0,
        radius=100.0,
        side_left=5.0,
        side_right=7.0,
        camber=0.0,
        direction=0.0,
        normal_x=0.0,
        normal_y=1.0,
        normal_z=0.0,
        segment_length=1.0,
        forward_x=1.0,
        forward_y=0.0,
        forward_z=0.0,
        tag=0.0,
        grade=0.0,
    )
    defaults.update(kwargs)
    return AIWaypoint(
        index=index,
        x=x,
        z=z,
        distance=distance,
        **defaults,
    )


def make_line(waypoints):
    return AILine(
        version=7,
        lap_time=0,
        sample_count=0,
        waypoints=tuple(waypoints),
        grid_offset=0,
        grid_size=0,
    )


def test_derives_geometry_for_closed_square():
    waypoints = [
        make_waypoint(0, 0, 0, 0),
        make_waypoint(1, 10, 0, 10),
        make_waypoint(2, 10, 10, 20),
        make_waypoint(3, 0, 10, 30),
    ]

    geometry = derive_track_geometry(make_line(waypoints))

    assert geometry.waypoint_count == 4
    assert geometry.length_m == pytest.approx(40.0)
    assert geometry.points[0].width_total_m == pytest.approx(12.0)


def test_heading_uses_xz_plane():
    waypoints = [
        make_waypoint(0, 0, 0, 0),
        make_waypoint(1, 10, 0, 10),
        make_waypoint(2, 10, 10, 20),
        make_waypoint(3, 0, 10, 30),
    ]

    geometry = derive_track_geometry(make_line(waypoints))

    assert geometry.points[0].heading_rad == pytest.approx(
        -math.pi / 4
    )


def test_elevation_gradient_is_derived():
    waypoints = [
        make_waypoint(0, 0, 0, 0, y=0),
        make_waypoint(1, 10, 0, 10, y=2),
        make_waypoint(2, 10, 10, 20, y=4),
        make_waypoint(3, 0, 10, 30, y=2),
    ]

    geometry = derive_track_geometry(make_line(waypoints))

    assert geometry.points[1].elevation_m == pytest.approx(2.0)
    assert geometry.points[1].elevation_gradient == pytest.approx(0.2)


def test_rejects_duplicate_consecutive_positions():
    waypoints = [
        make_waypoint(0, 0, 0, 0),
        make_waypoint(1, 0, 0, 1),
        make_waypoint(2, 10, 10, 2),
    ]

    with pytest.raises(ValueError, match="duplicate consecutive"):
        derive_track_geometry(make_line(waypoints))


def test_requires_three_waypoints():
    waypoints = [
        make_waypoint(0, 0, 0, 0),
        make_waypoint(1, 10, 0, 10),
    ]

    with pytest.raises(ValueError, match="at least three"):
        derive_track_geometry(make_line(waypoints))


def test_curvature_matches_known_circle():
    radius = 50.0
    count = 16

    waypoints = []
    for i in range(count):
        angle = 2.0 * math.pi * i / count
        waypoints.append(
            make_waypoint(
                i,
                radius * math.cos(angle),
                radius * math.sin(angle),
                radius * angle,
            )
        )

    geometry = derive_track_geometry(make_line(waypoints))

    for point in geometry.points:
        assert point.curvature_per_m == pytest.approx(
            1.0 / radius, rel=1e-6
        )


def test_curvature_sign_reverses_with_direction():
    radius = 50.0
    count = 16

    def circle_points(reverse=False):
        points = []
        for i in range(count):
            angle = 2.0 * math.pi * i / count
            if reverse:
                angle = -angle

            points.append(
                make_waypoint(
                    i,
                    radius * math.cos(angle),
                    radius * math.sin(angle),
                    radius * abs(angle),
                )
            )
        return points

    ccw = derive_track_geometry(make_line(circle_points()))
    cw = derive_track_geometry(make_line(circle_points(reverse=True)))

    assert all(p.curvature_per_m > 0 for p in ccw.points)
    assert all(p.curvature_per_m < 0 for p in cw.points)


def test_curvature_is_continuous_across_circle_seam():
    radius = 50.0
    count = 16

    waypoints = []
    for i in range(count):
        angle = 2.0 * math.pi * i / count
        waypoints.append(
            make_waypoint(
                i,
                radius * math.cos(angle),
                radius * math.sin(angle),
                radius * angle,
            )
        )

    geometry = derive_track_geometry(make_line(waypoints))
    curvatures = [p.curvature_per_m for p in geometry.points]

    assert curvatures[-1] == pytest.approx(curvatures[0], rel=1e-6)

def test_point_distance_uses_cumulative_horizontal_distance():
    waypoints = [
        make_waypoint(0, 0, 0, 0),
        make_waypoint(1, 10, 0, 11),
        make_waypoint(2, 10, 10, 22),
        make_waypoint(3, 0, 10, 33),
    ]

    geometry = derive_track_geometry(make_line(waypoints))

    assert [
        point.distance_m for point in geometry.points
    ] == pytest.approx([0.0, 10.0, 20.0, 30.0])

    assert [
        point.ai_distance_m for point in geometry.points
    ] == pytest.approx([0.0, 11.0, 22.0, 33.0])

    assert geometry.length_m == pytest.approx(40.0)

def test_at_progress_interpolates_between_waypoints():
    waypoints = [
        make_waypoint(0, 0, 0, 0, y=0, side_left=4, side_right=6),
        make_waypoint(1, 10, 0, 11, y=2, side_left=6, side_right=8),
        make_waypoint(2, 10, 10, 22),
        make_waypoint(3, 0, 10, 33),
    ]
    geometry = derive_track_geometry(make_line(waypoints))

    point = geometry.at_progress(0.125)

    assert point.distance_m == pytest.approx(5.0)
    assert point.x == pytest.approx(5.0)
    assert point.z == pytest.approx(0.0)
    assert point.elevation_m == pytest.approx(1.0)
    assert point.width_left_m == pytest.approx(5.0)
    assert point.width_right_m == pytest.approx(7.0)
    assert point.ai_distance_m is None


def test_at_progress_wraps_across_finish_line():
    waypoints = [
        make_waypoint(0, 0, 0, 0),
        make_waypoint(1, 10, 0, 10),
        make_waypoint(2, 10, 10, 20),
        make_waypoint(3, 0, 10, 30),
    ]
    geometry = derive_track_geometry(make_line(waypoints))

    point = geometry.at_progress(0.875)

    assert point.distance_m == pytest.approx(35.0)
    assert point.x == pytest.approx(0.0)
    assert point.z == pytest.approx(5.0)


@pytest.mark.parametrize("lap_pos", [-0.01, 1.0, float("nan"), float("inf")])
def test_at_progress_rejects_invalid_progress(lap_pos):
    geometry = derive_track_geometry(
        make_line([
            make_waypoint(0, 0, 0, 0),
            make_waypoint(1, 10, 0, 10),
            make_waypoint(2, 10, 10, 20),
        ])
    )

    with pytest.raises(ValueError, match="lap_pos"):
        geometry.at_progress(lap_pos)
    
