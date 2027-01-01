from __future__ import annotations

import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "reference" / "assettoCorsaGym" / "data_sets"
TARGET_TRACK = "ks_barcelona-layout_gp"
TARGET_CAR = "dallara_f317"

FOCUS_FIELDS = [
    "speed", "brakeStatus", "accStatus", "steerAngle", "RPM",
    "actualGear", "NormalizedSplinePosition", "LapCount", "currentTime",
    "lap time", "lastLapTime", "LapDist", "accelX", "accelY",
    "chassis velocity z", "angular_velocity_y",
    "SlipAngle_fl", "SlipAngle_fr", "SlipAngle_rl", "SlipAngle_rr",
    "tyre_slip_ratio_fl", "tyre_slip_ratio_fr",
    "tyre_slip_ratio_rl", "tyre_slip_ratio_rr",
]

def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None

def main() -> None:
    target = DATA_ROOT / TARGET_TRACK / TARGET_CAR
    files = sorted(target.glob("**/laps/*.pkl"))
    if not files:
        raise SystemExit(f"No pickle recordings found under: {target}")

    field_counts: Counter[str] = Counter()
    field_types: dict[str, Counter[str]] = defaultdict(Counter)
    numeric: dict[str, list[float]] = defaultdict(list)
    per_recording: list[tuple[str, int, int]] = []
    static_info_types: Counter[str] = Counter()
    errors: list[tuple[str, str]] = []

    for path in files:
        try:
            with path.open("rb") as handle:
                payload = pickle.load(handle)
            states = payload.get("states", []) if isinstance(payload, dict) else []
            static_info = payload.get("static_info") if isinstance(payload, dict) else None
            static_info_types[type(static_info).__name__] += 1
            if not isinstance(states, (list, tuple)):
                errors.append((str(path.relative_to(ROOT)), "states is not a list/tuple"))
                continue

            seen: set[str] = set()
            for state in states:
                if not isinstance(state, dict):
                    continue
                for key, value in state.items():
                    key = str(key)
                    seen.add(key)
                    field_types[key][type(value).__name__] += 1
                    number = finite_number(value)
                    if number is not None:
                        numeric[key].append(number)
            for key in seen:
                field_counts[key] += 1
            per_recording.append((path.name, len(states), len(seen)))
        except Exception as exc:
            errors.append((str(path.relative_to(ROOT)), f"{type(exc).__name__}: {exc}"))

    print(f"Target: {TARGET_TRACK} / {TARGET_CAR}")
    print(f"Pickle recordings found: {len(files)}")
    print(f"Recordings parsed:       {len(per_recording)}")
    print(f"Recording errors:        {len(errors)}")
    print(f"Total state samples:     {sum(row[1] for row in per_recording):,}")
    print(f"static_info types:       {dict(static_info_types)}")

    print("\nFIELD INVENTORY")
    print("field | recordings_present | observed_types | numeric_samples | min | median | max")
    keys = sorted(field_types)
    for key in keys:
        values = numeric.get(key, [])
        if values:
            ordered = sorted(values)
            n = len(ordered)
            median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
            stats = f"{len(values)} | {ordered[0]:.6g} | {median:.6g} | {ordered[-1]:.6g}"
        else:
            stats = "0 | - | - | -"
        print(
            f"{key} | {field_counts[key]}/{len(per_recording)} | "
            f"{dict(field_types[key])} | {stats}"
        )

    print("\nFOCUS FIELD PRESENCE")
    for key in FOCUS_FIELDS:
        print(f"{key}: {field_counts.get(key, 0)}/{len(per_recording)} recordings")

    print("\nRECORDINGS")
    for name, samples, fields in per_recording:
        print(f"{name} | samples={samples:,} | distinct_fields={fields}")

    if errors:
        print("\nERRORS")
        for path, error in errors:
            print(f"{path}: {error}")

    print(
        "\nNote: numeric ranges are raw stored values, pooled across samples. "
        "They do not establish physical units or sign conventions by themselves."
    )

if __name__ == "__main__":
    main()
