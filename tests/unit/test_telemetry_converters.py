"""Tests for raw-struct -> domain-model converters.

Building the ctypes structures in memory and round-tripping them through the
converters validates both the conversion logic and that the struct field names
match what the converters expect.
"""

from __future__ import annotations

import pytest
from src.telemetry import converters
from src.telemetry.shm_structs import (
    ACFlagType,
    ACSessionType,
    ACStatus,
    SPageFileGraphic,
    SPageFilePhysics,
    SPageFileStatic,
)


def _set_array(field: object, values: list[float]) -> None:
    for index, value in enumerate(values):
        field[index] = value  # type: ignore[index]


def test_physics_from_struct_maps_core_fields() -> None:
    raw = SPageFilePhysics()
    raw.packetId = 42
    raw.gas = 1.0
    raw.brake = 0.25
    raw.clutch = 0.0
    raw.steerAngle = -12.0
    raw.gear = 4
    raw.rpms = 7200
    raw.speedKmh = 210.5
    raw.fuel = 33.3
    _set_array(raw.accG, [0.4, -0.1, 1.2])
    _set_array(raw.velocity, [1.0, 0.0, 58.0])
    _set_array(raw.tyreCoreTemperature, [80.0, 81.0, 82.0, 83.0])
    _set_array(raw.tyreTempI, [85, 85, 85, 85])
    _set_array(raw.tyreTempM, [84, 84, 84, 84])
    _set_array(raw.tyreTempO, [83, 83, 83, 83])
    _set_array(raw.wheelsPressure, [27.0, 27.1, 26.9, 27.2])
    _set_array(raw.tyreWear, [99.0, 98.0, 97.0, 96.0])
    _set_array(raw.wheelSlip, [0.1, 0.2, 0.3, 0.4])
    _set_array(raw.brakeTemp, [300, 310, 290, 295])
    _set_array(raw.suspensionTravel, [0.01, 0.02, 0.03, 0.04])
    raw.tc = 0.5
    raw.abs = 0.3
    raw.turboBoost = 1.1
    raw.brakeBias = 0.57
    raw.airTemp = 22.0
    raw.roadTemp = 31.0

    physics = converters.physics_from_struct(raw)

    assert physics.packet_id == 42
    assert physics.gear == 4
    assert physics.gear_label == "3"
    assert physics.rpm == 7200
    assert physics.speed_kmh == pytest.approx(210.5, abs=1e-3)
    # Longitudinal g maps to the third (z) axis of the acceleration vector.
    assert physics.g_force_longitudinal == physics.g_force[2]
    assert physics.tyre_core_temp.as_tuple() == (80.0, 81.0, 82.0, 83.0)
    assert physics.tyre_pressure.front_left == pytest.approx(27.0, abs=1e-4)
    assert physics.brake_bias == pytest.approx(0.57, abs=1e-4)


def test_graphics_from_struct_maps_enums_and_strings() -> None:
    raw = SPageFileGraphic()
    raw.packetId = 7
    raw.status = ACStatus.LIVE
    raw.session = ACSessionType.QUALIFY
    raw.currentTime = "1:30.500"
    raw.completedLaps = 3
    raw.position = 2
    raw.iCurrentTime = 90500
    raw.normalizedCarPosition = 0.42
    _set_array(raw.carCoordinates, [12.0, 1.0, 34.0])
    raw.isInPit = 0
    raw.isInPitLane = 1
    raw.flag = ACFlagType.YELLOW
    raw.tyreCompound = "medium"
    raw.surfaceGrip = 0.98

    graphics = converters.graphics_from_struct(raw)

    assert graphics.status is ACStatus.LIVE
    assert graphics.session_type is ACSessionType.QUALIFY
    assert graphics.current_time == "1:30.500"
    assert graphics.completed_laps == 3
    assert round(graphics.normalized_car_position, 2) == 0.42
    assert graphics.is_in_pit is False
    assert graphics.is_in_pit_lane is True
    assert graphics.flag is ACFlagType.YELLOW
    assert graphics.tyre_compound == "medium"


def test_graphics_unknown_session_falls_back_to_unknown() -> None:
    raw = SPageFileGraphic()
    raw.session = 99  # not a valid AC_SESSION_TYPE
    graphics = converters.graphics_from_struct(raw)
    assert graphics.session_type is ACSessionType.UNKNOWN


def test_static_from_struct_maps_fields() -> None:
    raw = SPageFileStatic()
    raw.smVersion = "1.14.3"
    raw.acVersion = "1.16.4"
    raw.numCars = 12
    raw.carModel = "ks_ferrari_488_gt3"
    raw.track = "ks_red_bull_ring"
    raw.trackConfiguration = "layout_gp"
    raw.sectorCount = 3
    raw.maxRpm = 8500
    raw.maxFuel = 90.0
    raw.trackSPlineLength = 4318.0
    raw.penaltiesEnabled = 1
    raw.pitWindowStart = 5
    raw.pitWindowEnd = 15

    static = converters.static_from_struct(raw)

    assert static.car_model == "ks_ferrari_488_gt3"
    assert static.track == "ks_red_bull_ring"
    assert static.track_configuration == "layout_gp"
    assert static.num_cars == 12
    assert static.max_rpm == 8500
    assert static.penalties_enabled is True
    assert static.pit_window_end == 15


def test_frame_from_structs_assembles_full_frame() -> None:
    physics = SPageFilePhysics()
    physics.rpms = 6000
    graphics = SPageFileGraphic()
    graphics.status = ACStatus.LIVE
    static = SPageFileStatic()
    static.track = "ks_laguna_seca"

    frame = converters.frame_from_structs(
        physics, graphics, static, timestamp=12.5
    )

    assert frame.timestamp == 12.5
    assert frame.physics.rpm == 6000
    assert frame.static_info.track == "ks_laguna_seca"
    assert frame.is_live is True




def test_physics_from_struct_maps_extended_fields() -> None:
    raw = SPageFilePhysics()

    raw.heading = 1.1
    raw.pitch = 0.2
    raw.roll = -0.3
    raw.cgHeight = 0.15
    _set_array(raw.localAngularVel, [1.0, 2.0, 3.0])
    _set_array(raw.localVelocity, [4.0, 5.0, 6.0])
    _set_array(raw.wheelLoad, [100.0, 110.0, 120.0, 130.0])
    _set_array(raw.wheelAngularSpeed, [10.0, 20.0, 30.0, 40.0])
    _set_array(raw.tyreDirtyLevel, [0.1, 0.2, 0.3, 0.4])
    _set_array(raw.camberRAD, [0.01, 0.02, 0.03, 0.04])
    _set_array(raw.rideHeight, [0.05, 0.06])
    _set_array(raw.carDamage, [1.0, 2.0, 3.0, 4.0, 5.0])

    raw.numberOfTyresOut = 2
    raw.pitLimiterOn = 1
    raw.autoShifterOn = 1
    raw.isAIControlled = 1

    raw.drs = 1.0
    raw.drsAvailable = 1
    raw.drsEnabled = 1
    raw.kersCharge = 0.5
    raw.kersInput = 0.6
    raw.kersCurrentKJ = 12.5
    raw.ersRecoveryLevel = 2
    raw.ersPowerLevel = 3
    raw.ersHeatCharging = 1
    raw.ersIsCharging = 1
    raw.engineBrake = 4

    raw.ballast = 20.0
    raw.airDensity = 1.2
    raw.finalFF = 0.8
    raw.performanceMeter = 0.9

    physics = converters.physics_from_struct(raw)

    assert physics.heading == pytest.approx(1.1)
    assert physics.pitch == pytest.approx(0.2)
    assert physics.roll == pytest.approx(-0.3)
    assert physics.cg_height == pytest.approx(0.15)
    assert physics.local_angular_velocity == (1.0, 2.0, 3.0)
    assert physics.local_velocity == (4.0, 5.0, 6.0)

    assert physics.wheel_load.as_tuple() == (100.0, 110.0, 120.0, 130.0)
    assert physics.wheel_angular_speed.as_tuple() == (10.0, 20.0, 30.0, 40.0)
    assert physics.tyre_dirty_level.as_tuple() == pytest.approx(
        (0.1, 0.2, 0.3, 0.4)
    )
    assert physics.camber_rad.as_tuple() == pytest.approx(
        (0.01, 0.02, 0.03, 0.04)
    )
    assert physics.ride_height == pytest.approx((0.05, 0.06))
    assert physics.car_damage == (1.0, 2.0, 3.0, 4.0, 5.0)

    assert physics.number_of_tyres_out == 2
    assert physics.pit_limiter_on is True
    assert physics.auto_shifter_on is True
    assert physics.is_ai_controlled is True

    assert physics.drs == pytest.approx(1.0)
    assert physics.drs_available is True
    assert physics.drs_enabled is True
    assert physics.kers_charge == pytest.approx(0.5)
    assert physics.kers_input == pytest.approx(0.6)
    assert physics.kers_current_kj == pytest.approx(12.5)
    assert physics.ers_recovery_level == 2
    assert physics.ers_power_level == 3
    assert physics.ers_heat_charging is True
    assert physics.ers_is_charging is True
    assert physics.engine_brake == 4

    assert physics.ballast == pytest.approx(20.0)
    assert physics.air_density == pytest.approx(1.2)
    assert physics.final_ff == pytest.approx(0.8)
    assert physics.performance_meter == pytest.approx(0.9)


def test_physics_contact_geometry_preserves_wheel_xyz_order() -> None:
    raw = SPageFilePhysics()

    # The ctypes declaration is physically represented as 3 rows x 4 columns.
    # Fill the underlying sequence with four consecutive XYZ vectors.
    values = list(range(1, 13))

    for index, value in enumerate(values):
        raw.tyreContactPoint[index // 4][index % 4] = float(value)
        raw.tyreContactNormal[index // 4][index % 4] = float(value + 20)
        raw.tyreContactHeading[index // 4][index % 4] = float(value + 40)

    physics = converters.physics_from_struct(raw)

    assert physics.tyre_contact_point == (
        (1.0, 2.0, 3.0),
        (4.0, 5.0, 6.0),
        (7.0, 8.0, 9.0),
        (10.0, 11.0, 12.0),
    )

    assert physics.tyre_contact_normal == (
        (21.0, 22.0, 23.0),
        (24.0, 25.0, 26.0),
        (27.0, 28.0, 29.0),
        (30.0, 31.0, 32.0),
    )

    assert physics.tyre_contact_heading == (
        (41.0, 42.0, 43.0),
        (44.0, 45.0, 46.0),
        (47.0, 48.0, 49.0),
        (50.0, 51.0, 52.0),
    )


def test_graphics_from_struct_maps_extended_fields() -> None:
    raw = SPageFileGraphic()

    raw.penaltyTime = 5.5
    raw.replayTimeMultiplier = 2.0
    raw.idealLineOn = 1
    raw.mandatoryPitDone = 1
    raw.windSpeed = 12.0
    raw.windDirection = 1.57

    graphics = converters.graphics_from_struct(raw)

    assert graphics.penalty_time == pytest.approx(5.5)
    assert graphics.replay_time_multiplier == pytest.approx(2.0)
    assert graphics.ideal_line_on is True
    assert graphics.mandatory_pit_done is True
    assert graphics.wind_speed == pytest.approx(12.0)
    assert graphics.wind_direction == pytest.approx(1.57)


def test_static_from_struct_maps_extended_fields() -> None:
    raw = SPageFileStatic()

    raw.numberOfSessions = 4
    raw.playerName = "Test"
    raw.playerSurname = "Driver"
    raw.playerNick = "Racer"

    _set_array(raw.suspensionMaxTravel, [0.1, 0.2, 0.3, 0.4])
    _set_array(raw.tyreRadius, [0.32, 0.32, 0.33, 0.33])

    raw.maxTurboBoost = 2.5
    raw.aidFuelRate = 1.0
    raw.aidTireRate = 1.0
    raw.aidMechanicalDamage = 0.5
    raw.aidAllowTyreBlankets = 1
    raw.aidStability = 0.0
    raw.aidAutoClutch = 1
    raw.aidAutoBlip = 1

    raw.hasDRS = 1
    raw.hasERS = 1
    raw.hasKERS = 1
    raw.kersMaxJ = 10000.0
    raw.engineBrakeSettingsCount = 5
    raw.ersPowerControllerCount = 4
    raw.ersMaxJ = 20000.0

    raw.isTimedRace = 1
    raw.hasExtraLap = 1
    raw.reversedGridPositions = 3

    static = converters.static_from_struct(raw)

    assert static.number_of_sessions == 4
    assert static.player_name == "Test"
    assert static.player_surname == "Driver"
    assert static.player_nick == "Racer"

    assert static.suspension_max_travel.as_tuple() == pytest.approx(
        (0.1, 0.2, 0.3, 0.4)
    )
    assert static.tyre_radius.as_tuple() == pytest.approx(
        (0.32, 0.32, 0.33, 0.33)
    )

    assert static.max_turbo_boost == pytest.approx(2.5)
    assert static.aid_fuel_rate == pytest.approx(1.0)
    assert static.aid_tyre_rate == pytest.approx(1.0)
    assert static.aid_mechanical_damage == pytest.approx(0.5)
    assert static.aid_allow_tyre_blankets is True
    assert static.aid_auto_clutch is True
    assert static.aid_auto_blip is True

    assert static.has_drs is True
    assert static.has_ers is True
    assert static.has_kers is True
    assert static.kers_max_j == pytest.approx(10000.0)
    assert static.engine_brake_settings_count == 5
    assert static.ers_power_controller_count == 4
    assert static.ers_max_j == pytest.approx(20000.0)

    assert static.is_timed_race is True
    assert static.has_extra_lap is True
    assert static.reversed_grid_positions == 3


