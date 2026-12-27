"""Validated, immutable domain models for Assetto Corsa telemetry."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

from pydantic import BaseModel, ConfigDict

from src.telemetry.shm_structs import ACFlagType, ACSessionType, ACStatus

_GEAR_LABELS = {0: "R", 1: "N"}

Vector3: TypeAlias = tuple[float, float, float]
Vector2: TypeAlias = tuple[float, float]
DamageLevels: TypeAlias = tuple[float, float, float, float, float]
WheelVectors: TypeAlias = tuple[
    Vector3, Vector3, Vector3, Vector3
]


class Wheels(BaseModel):
    """Four-wheel values in FL, FR, RL, RR order."""

    model_config = ConfigDict(frozen=True)

    front_left: float
    front_right: float
    rear_left: float
    rear_right: float

    @classmethod
    def of(cls, values: Sequence[float]) -> Wheels:
        if len(values) != 4:
            raise ValueError(f"expected 4 wheel values, got {len(values)}")
        fl, fr, rl, rr = values
        return cls(front_left=fl, front_right=fr,
                   rear_left=rl, rear_right=rr)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.front_left, self.front_right,
                self.rear_left, self.rear_right)

    @property
    def front_axle_avg(self) -> float:
        return (self.front_left + self.front_right) / 2.0

    @property
    def rear_axle_avg(self) -> float:
        return (self.rear_left + self.rear_right) / 2.0


_ZERO_WHEELS = Wheels.of((0.0, 0.0, 0.0, 0.0))
_ZERO_VECTOR: Vector3 = (0.0, 0.0, 0.0)
_ZERO_WHEEL_VECTORS: WheelVectors = (
    _ZERO_VECTOR, _ZERO_VECTOR, _ZERO_VECTOR, _ZERO_VECTOR,
)


class ACPhysics(BaseModel):
    """Physics telemetry for the player's car."""

    model_config = ConfigDict(frozen=True)

    packet_id: int

    # Driver inputs and powertrain.
    gas: float
    brake: float
    clutch: float
    steer_angle: float
    gear: int
    rpm: int
    speed_kmh: float
    fuel: float

    # Motion.
    g_force: Vector3
    velocity: Vector3
    heading: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    cg_height: float = 0.0
    local_angular_velocity: Vector3 = _ZERO_VECTOR
    local_velocity: Vector3 = _ZERO_VECTOR

    # Tyres and suspension.
    tyre_core_temp: Wheels
    tyre_temp_inner: Wheels
    tyre_temp_middle: Wheels
    tyre_temp_outer: Wheels
    tyre_pressure: Wheels
    tyre_wear: Wheels
    wheel_slip: Wheels
    wheel_load: Wheels = _ZERO_WHEELS
    wheel_angular_speed: Wheels = _ZERO_WHEELS
    tyre_dirty_level: Wheels = _ZERO_WHEELS
    camber_rad: Wheels = _ZERO_WHEELS
    brake_temp: Wheels
    suspension_travel: Wheels
    ride_height: Vector2 = (0.0, 0.0)

    # Contact geometry: FL, FR, RL, RR; each is an XYZ vector.
    tyre_contact_point: WheelVectors = _ZERO_WHEEL_VECTORS
    tyre_contact_normal: WheelVectors = _ZERO_WHEEL_VECTORS
    tyre_contact_heading: WheelVectors = _ZERO_WHEEL_VECTORS

    # Vehicle condition and state.
    car_damage: DamageLevels = (0.0, 0.0, 0.0, 0.0, 0.0)
    number_of_tyres_out: int = 0
    pit_limiter_on: bool = False
    auto_shifter_on: bool = False
    is_ai_controlled: bool = False

    # Electronics and energy systems.
    tc: float
    abs: float
    drs: float = 0.0
    drs_available: bool = False
    drs_enabled: bool = False
    kers_charge: float = 0.0
    kers_input: float = 0.0
    kers_current_kj: float = 0.0
    ers_recovery_level: int = 0
    ers_power_level: int = 0
    ers_heat_charging: bool = False
    ers_is_charging: bool = False
    engine_brake: int = 0

    # Engine, aero and environment.
    turbo_boost: float
    ballast: float = 0.0
    air_density: float = 0.0
    air_temp: float
    road_temp: float
    final_ff: float = 0.0
    performance_meter: float = 0.0
    brake_bias: float

    @property
    def g_force_lateral(self) -> float:
        return self.g_force[0]

    @property
    def g_force_vertical(self) -> float:
        return self.g_force[1]

    @property
    def g_force_longitudinal(self) -> float:
        return self.g_force[2]

    @property
    def gear_label(self) -> str:
        return _GEAR_LABELS.get(self.gear, str(self.gear - 1))


class ACGraphics(BaseModel):
    """Session and graphics telemetry."""

    model_config = ConfigDict(frozen=True)

    packet_id: int
    status: ACStatus
    session_type: ACSessionType

    current_time: str
    last_time: str
    best_time: str
    split: str

    completed_laps: int
    position: int

    current_time_ms: int
    last_time_ms: int
    best_time_ms: int
    session_time_left: float
    distance_traveled: float

    current_sector_index: int
    last_sector_time_ms: int
    number_of_laps: int

    is_in_pit: bool
    is_in_pit_lane: bool

    tyre_compound: str
    normalized_car_position: float
    car_coordinates: Vector3
    flag: ACFlagType
    surface_grip: float

    replay_time_multiplier: float = 0.0
    penalty_time: float = 0.0
    ideal_line_on: bool = False
    mandatory_pit_done: bool = False
    wind_speed: float = 0.0
    wind_direction: float = 0.0


class ACStaticInfo(BaseModel):
    """Static session and vehicle information."""

    model_config = ConfigDict(frozen=True)

    sm_version: str
    ac_version: str
    num_cars: int
    car_model: str
    track: str
    track_configuration: str
    car_skin: str
    sector_count: int
    max_torque: float
    max_power: float
    max_rpm: int
    max_fuel: float
    track_spline_length: float
    penalties_enabled: bool
    pit_window_start: int
    pit_window_end: int

    number_of_sessions: int = 0
    player_name: str = ""
    player_surname: str = ""
    player_nick: str = ""

    suspension_max_travel: Wheels = _ZERO_WHEELS
    tyre_radius: Wheels = _ZERO_WHEELS
    max_turbo_boost: float = 0.0

    aid_fuel_rate: float = 0.0
    aid_tyre_rate: float = 0.0
    aid_mechanical_damage: float = 0.0
    aid_allow_tyre_blankets: bool = False
    aid_stability: float = 0.0
    aid_auto_clutch: bool = False
    aid_auto_blip: bool = False

    has_drs: bool = False
    has_ers: bool = False
    has_kers: bool = False
    kers_max_j: float = 0.0
    engine_brake_settings_count: int = 0
    ers_power_controller_count: int = 0
    ers_max_j: float = 0.0

    is_timed_race: bool = False
    has_extra_lap: bool = False
    reversed_grid_positions: int = 0


class TelemetryFrame(BaseModel):
    """Immutable snapshot of all telemetry pages."""

    model_config = ConfigDict(frozen=True)

    timestamp: float
    physics: ACPhysics
    graphics: ACGraphics
    static_info: ACStaticInfo

    @property
    def is_live(self) -> bool:
        return self.graphics.status is ACStatus.LIVE
