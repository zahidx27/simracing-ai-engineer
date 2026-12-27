
"""Convert raw shared-memory structures into validated domain models."""

from __future__ import annotations

from collections.abc import Iterable

from src.telemetry.models import (
    ACGraphics,
    ACPhysics,
    ACStaticInfo,
    TelemetryFrame,
    Wheels,
)
from src.telemetry.shm_structs import (
    ACFlagType,
    ACSessionType,
    ACStatus,
    SPageFileGraphic,
    SPageFilePhysics,
    SPageFileStatic,
)


def _vec3(array: Iterable[float]) -> tuple[float, float, float]:
    """Convert a three-element ctypes array into a float tuple."""
    x, y, z = list(array)
    return (float(x), float(y), float(z))


def _vec2(array: Iterable[float]) -> tuple[float, float]:
    """Convert a two-element ctypes array into a float tuple."""
    x, y = list(array)
    return (float(x), float(y))


def _wheel_vectors(array: Iterable[Iterable[float]]) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Read four consecutive XYZ vectors from the underlying memory order.

    The current ctypes declaration represents the C [4][3] array as
    [3][4]. Flattening first preserves the actual memory order.
    """
    flat = [float(value) for row in array for value in row]

    if len(flat) != 12:
        raise ValueError(f"expected 12 contact coordinates, got {len(flat)}")

    return (
        (flat[0], flat[1], flat[2]),
        (flat[3], flat[4], flat[5]),
        (flat[6], flat[7], flat[8]),
        (flat[9], flat[10], flat[11]),
    )


def physics_from_struct(raw: SPageFilePhysics) -> ACPhysics:
    """Map every SPageFilePhysics field into ACPhysics."""
    return ACPhysics(
        packet_id=int(raw.packetId),

        # Driver inputs and powertrain.
        gas=float(raw.gas),
        brake=float(raw.brake),
        clutch=float(raw.clutch),
        steer_angle=float(raw.steerAngle),
        gear=int(raw.gear),
        rpm=int(raw.rpms),
        speed_kmh=float(raw.speedKmh),
        fuel=float(raw.fuel),

        # Motion.
        g_force=_vec3(raw.accG),
        velocity=_vec3(raw.velocity),
        heading=float(raw.heading),
        pitch=float(raw.pitch),
        roll=float(raw.roll),
        cg_height=float(raw.cgHeight),
        local_angular_velocity=_vec3(raw.localAngularVel),
        local_velocity=_vec3(raw.localVelocity),

        # Tyres and suspension.
        tyre_core_temp=Wheels.of(raw.tyreCoreTemperature),
        tyre_temp_inner=Wheels.of(raw.tyreTempI),
        tyre_temp_middle=Wheels.of(raw.tyreTempM),
        tyre_temp_outer=Wheels.of(raw.tyreTempO),
        tyre_pressure=Wheels.of(raw.wheelsPressure),
        tyre_wear=Wheels.of(raw.tyreWear),
        wheel_slip=Wheels.of(raw.wheelSlip),
        wheel_load=Wheels.of(raw.wheelLoad),
        wheel_angular_speed=Wheels.of(raw.wheelAngularSpeed),
        tyre_dirty_level=Wheels.of(raw.tyreDirtyLevel),
        camber_rad=Wheels.of(raw.camberRAD),
        brake_temp=Wheels.of(raw.brakeTemp),
        suspension_travel=Wheels.of(raw.suspensionTravel),
        ride_height=_vec2(raw.rideHeight),

        tyre_contact_point=_wheel_vectors(raw.tyreContactPoint),
        tyre_contact_normal=_wheel_vectors(raw.tyreContactNormal),
        tyre_contact_heading=_wheel_vectors(raw.tyreContactHeading),

        # Vehicle condition and state.
        car_damage=tuple(float(value) for value in raw.carDamage),
        number_of_tyres_out=int(raw.numberOfTyresOut),
        pit_limiter_on=bool(raw.pitLimiterOn),
        auto_shifter_on=bool(raw.autoShifterOn),
        is_ai_controlled=bool(raw.isAIControlled),

        # Electronics and energy systems.
        tc=float(raw.tc),
        abs=float(raw.abs),
        drs=float(raw.drs),
        drs_available=bool(raw.drsAvailable),
        drs_enabled=bool(raw.drsEnabled),
        kers_charge=float(raw.kersCharge),
        kers_input=float(raw.kersInput),
        kers_current_kj=float(raw.kersCurrentKJ),
        ers_recovery_level=float(raw.ersRecoveryLevel),
        ers_power_level=float(raw.ersPowerLevel),
        ers_heat_charging=float(raw.ersHeatCharging),
        ers_is_charging=bool(raw.ersIsCharging),
        engine_brake=float(raw.engineBrake),

        # Engine, aero and environment.
        turbo_boost=float(raw.turboBoost),
        ballast=float(raw.ballast),
        air_density=float(raw.airDensity),
        air_temp=float(raw.airTemp),
        road_temp=float(raw.roadTemp),
        final_ff=float(raw.finalFF),
        performance_meter=float(raw.performanceMeter),
        brake_bias=float(raw.brakeBias),
    )


def graphics_from_struct(raw: SPageFileGraphic) -> ACGraphics:
    """Map every SPageFileGraphic field into ACGraphics."""
    return ACGraphics(
        packet_id=int(raw.packetId),
        status=ACStatus(int(raw.status)),
        session_type=_safe_session_type(int(raw.session)),
        current_time=str(raw.currentTime),
        last_time=str(raw.lastTime),
        best_time=str(raw.bestTime),
        split=str(raw.split),
        completed_laps=int(raw.completedLaps),
        position=int(raw.position),
        current_time_ms=int(raw.iCurrentTime),
        last_time_ms=int(raw.iLastTime),
        best_time_ms=int(raw.iBestTime),
        session_time_left=float(raw.sessionTimeLeft),
        distance_traveled=float(raw.distanceTraveled),
        current_sector_index=int(raw.currentSectorIndex),
        last_sector_time_ms=int(raw.lastSectorTime),
        number_of_laps=int(raw.numberOfLaps),
        is_in_pit=bool(raw.isInPit),
        is_in_pit_lane=bool(raw.isInPitLane),
        tyre_compound=str(raw.tyreCompound),
        replay_time_multiplier=float(raw.replayTimeMultiplier),
        normalized_car_position=float(raw.normalizedCarPosition),
        car_coordinates=_vec3(raw.carCoordinates),
        penalty_time=float(raw.penaltyTime),
        flag=ACFlagType(int(raw.flag)),
        ideal_line_on=bool(raw.idealLineOn),
        surface_grip=float(raw.surfaceGrip),
        mandatory_pit_done=bool(raw.mandatoryPitDone),
        wind_speed=float(raw.windSpeed),
        wind_direction=float(raw.windDirection),
    )


def static_from_struct(raw: SPageFileStatic) -> ACStaticInfo:
    """Map every SPageFileStatic field into ACStaticInfo."""
    return ACStaticInfo(
        sm_version=str(raw.smVersion),
        ac_version=str(raw.acVersion),
        number_of_sessions=int(raw.numberOfSessions),
        num_cars=int(raw.numCars),
        car_model=str(raw.carModel),
        track=str(raw.track),
        player_name=str(raw.playerName),
        player_surname=str(raw.playerSurname),
        player_nick=str(raw.playerNick),
        sector_count=int(raw.sectorCount),
        max_torque=float(raw.maxTorque),
        max_power=float(raw.maxPower),
        max_rpm=int(raw.maxRpm),
        max_fuel=float(raw.maxFuel),
        suspension_max_travel=Wheels.of(raw.suspensionMaxTravel),
        tyre_radius=Wheels.of(raw.tyreRadius),
        max_turbo_boost=float(raw.maxTurboBoost),
        air_temp=float(raw.airTemp),
        road_temp=float(raw.roadTemp),
        penalties_enabled=bool(raw.penaltiesEnabled),
        aid_fuel_rate=float(raw.aidFuelRate),
        aid_tyre_rate=float(raw.aidTireRate),
        aid_mechanical_damage=float(raw.aidMechanicalDamage),
        aid_allow_tyre_blankets=bool(raw.aidAllowTyreBlankets),
        aid_stability=float(raw.aidStability),
        aid_auto_clutch=bool(raw.aidAutoClutch),
        aid_auto_blip=bool(raw.aidAutoBlip),
        has_drs=bool(raw.hasDRS),
        has_ers=bool(raw.hasERS),
        has_kers=bool(raw.hasKERS),
        kers_max_j=float(raw.kersMaxJ),
        engine_brake_settings_count=int(raw.engineBrakeSettingsCount),
        ers_power_controller_count=int(raw.ersPowerControllerCount),
        track_spline_length=float(raw.trackSPlineLength),
        track_configuration=str(raw.trackConfiguration),
        ers_max_j=float(raw.ersMaxJ),
        is_timed_race=bool(raw.isTimedRace),
        has_extra_lap=bool(raw.hasExtraLap),
        car_skin=str(raw.carSkin),
        reversed_grid_positions=int(raw.reversedGridPositions),
        pit_window_start=int(raw.pitWindowStart),
        pit_window_end=int(raw.pitWindowEnd),
    )


def frame_from_structs(
    physics: SPageFilePhysics,
    graphics: SPageFileGraphic,
    static: SPageFileStatic,
    *,
    timestamp: float,
) -> TelemetryFrame:
    """Assemble a TelemetryFrame from the three raw shared-memory pages."""
    return TelemetryFrame(
        timestamp=timestamp,
        physics=physics_from_struct(physics),
        graphics=graphics_from_struct(graphics),
        static_info=static_from_struct(static),
    )


def _safe_session_type(value: int) -> ACSessionType:
    """Coerce a raw session value, tolerating unexpected codes."""
    try:
        return ACSessionType(value)
    except ValueError:
        return ACSessionType.UNKNOWN
