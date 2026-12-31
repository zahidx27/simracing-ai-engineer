from __future__ import annotations

import configparser
import csv
import math
import pickle
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data/reference/assettoCorsaGym/data_sets"
LAP_AUDIT = ROOT / "data/processed/assetto_corsa_gym/usable_reference_laps.csv"
SECTIONS_FILE = ROOT / "data/sections_barcelona.ini"
OUT_FILE = ROOT / "data/processed/assetto_corsa_gym/barcelona_dallara_corner_events.csv"

TRACK = "ks_barcelona-layout_gp"
CAR = "dallara_f317"

# Initial candidate thresholds; these are calibration parameters, not physical limits.
YAW_ON = 0.08       # rad/s
YAW_OFF = 0.05      # rad/s
MIN_EVENT_SAMPLES = 6
MAX_GAP_SAMPLES = 2
STEER_LEAD_SAMPLES = 2
THROTTLE_ON = 0.10
THROTTLE_SUSTAINED = 5
NOMINAL_HZ = 25.0


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError, OverflowError):
        return None


def median(values):
    return statistics.median(values) if values else None


def quantile(values, q):
    if not values:
        return None
    xs = sorted(values)
    p = (len(xs) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return xs[lo] + (xs[hi] - xs[lo]) * (p - lo)


def load_sections():
    parser = configparser.ConfigParser()
    parser.read(SECTIONS_FILE, encoding="utf-8")
    result = []
    for name in parser.sections():
        try:
            result.append({
                "name": parser[name].get("TEXT", name),
                "start": float(parser[name]["IN"]),
                "end": float(parser[name]["OUT"]),
            })
        except (KeyError, ValueError):
            pass
    return result


def section_at(position, sections):
    if position is None:
        return None
    for sec in sections:
        a, b = sec["start"], sec["end"]
        if (a <= position <= b) if a <= b else (position >= a or position <= b):
            return sec["name"]
    return None


def bridge_gaps(active, max_gap):
    result = active[:]
    i = 0
    while i < len(result):
        if result[i]:
            i += 1
            continue
        start = i
        while i < len(result) and not result[i]:
            i += 1
        if (
            i - start <= max_gap
            and start > 0
            and i < len(result)
            and result[start - 1]
            and result[i]
        ):
            result[start:i] = [True] * (i - start)
    return result


def detect_yaw_events(yaw):
    active = []
    in_corner = False

    for value in yaw:
        magnitude = abs(value) if value is not None else 0.0

        if not in_corner and magnitude >= YAW_ON:
            in_corner = True
        elif in_corner and magnitude <= YAW_OFF:
            in_corner = False

        active.append(in_corner)

    active = bridge_gaps(active, MAX_GAP_SAMPLES)

    events = []
    i = 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        start = i
        while i + 1 < len(active) and active[i + 1]:
            i += 1
        end = i
        if end - start + 1 >= MIN_EVENT_SAMPLES:
            events.append((start, end))
        i += 1

    return events


def sustained_throttle_index(throttle, start, end):
    for i in range(start, end - THROTTLE_SUSTAINED + 2):
        window = throttle[i:i + THROTTLE_SUSTAINED]
        if all(x is not None and x >= THROTTLE_ON for x in window):
            return i
    return None


def main():
    if not LAP_AUDIT.exists():
        raise SystemExit(f"Missing {LAP_AUDIT}")
    if not SECTIONS_FILE.exists():
        raise SystemExit(f"Missing {SECTIONS_FILE}")

    sections = load_sections()
    with LAP_AUDIT.open(newline="", encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))

    selected = [
        r for r in manifest
        if r["track_layout"] == TRACK
        and r["car"] == CAR
        and r["quality"] in {"strict_clean", "near_clean"}
    ]

    output = []
    errors = []
    lap_counts = []
    signal_coverage = []

    for row in selected:
        path = (
            DATA_ROOT / TRACK / CAR / row["stint"]
            / "laps" / row["recording"]
        )
        label = f'{row["recording"]} lap={row["lap"]}'

        try:
            with path.open("rb") as f:
                states = pickle.load(f)["states"]

            lap_no = int(float(row["lap"]))
            samples = [
                s for s in states
                if isinstance(s, dict)
                and number(s.get("LapCount")) is not None
                and int(float(s["LapCount"])) == lap_no
            ]

            if len(samples) < 100:
                errors.append(f"{label}: only {len(samples)} samples")
                continue

            fields = (
                "NormalizedSplinePosition", "speed",
                "angular_velocity_y", "accelX",
                "steerAngle", "brakeStatus", "accStatus",
            )
            data = {
                key: [number(s.get(key)) for s in samples]
                for key in fields
            }

            pos = data["NormalizedSplinePosition"]
            speed = data["speed"]
            yaw = data["angular_velocity_y"]
            lateral = data["accelX"]
            steer = data["steerAngle"]
            brake = data["brakeStatus"]
            throttle = data["accStatus"]

            valid_yaw = sum(x is not None for x in yaw)
            signal_coverage.append(valid_yaw / len(yaw))
            events = detect_yaw_events(yaw)
            lap_counts.append(len(events))

            for event_no, (start, end) in enumerate(events, 1):
                valid_yaw_indices = [
                    i for i in range(start, end + 1)
                    if yaw[i] is not None
                ]
                if not valid_yaw_indices:
                    continue

                peak_yaw_idx = max(
                    valid_yaw_indices,
                    key=lambda i: abs(yaw[i]),
                )

                valid_speed = [
                    i for i in range(start, end + 1)
                    if speed[i] is not None
                ]
                min_speed_idx = (
                    min(valid_speed, key=lambda i: speed[i])
                    if valid_speed else None
                )

                valid_lateral = [
                    i for i in range(start, end + 1)
                    if lateral[i] is not None
                ]
                peak_lateral_idx = (
                    max(valid_lateral, key=lambda i: abs(lateral[i]))
                    if valid_lateral else None
                )

                # Steering is observed to lead yaw rate by ~2 samples.
                aligned_steer_idx = max(0, start - STEER_LEAD_SAMPLES)

                # Brake onset in a short look-back window before yaw onset.
                brake_search_start = max(0, start - 30)
                brake_indices = [
                    i for i in range(brake_search_start, start + 1)
                    if brake[i] is not None and brake[i] >= 0.05
                ]
                brake_onset_idx = brake_indices[0] if brake_indices else None

                # Sustained throttle after peak yaw response.
                throttle_idx = sustained_throttle_index(
                    throttle, peak_yaw_idx, end
                )

                def value(channel, index):
                    return channel[index] if index is not None else None

                peak_pos = value(pos, peak_yaw_idx)
                min_speed = value(speed, min_speed_idx)

                event = {
                    "recording": row["recording"],
                    "driver": row["driver"],
                    "stint": row["stint"],
                    "lap": lap_no,
                    "quality": row["quality"],
                    "event_index": event_no,
                    "start_sample": start,
                    "end_sample": end,
                    "duration_est_s": (end - start + 1) / NOMINAL_HZ,
                    "start_pos": value(pos, start),
                    "end_pos": value(pos, end),
                    "peak_yaw_pos": peak_pos,
                    "section_at_peak_yaw": section_at(peak_pos, sections),
                    "peak_abs_yaw_rate_rad_s": abs(yaw[peak_yaw_idx]),
                    "yaw_rate_signed_at_peak": yaw[peak_yaw_idx],
                    "speed_at_yaw_onset_kmh": (
                        value(speed, start) * 3.6
                        if value(speed, start) is not None else None
                    ),
                    "min_speed_in_yaw_event_kmh": (
                        min_speed * 3.6 if min_speed is not None else None
                    ),
                    "min_speed_pos": value(pos, min_speed_idx),
                    "peak_abs_lateral_signal": (
                        abs(lateral[peak_lateral_idx])
                        if peak_lateral_idx is not None else None
                    ),
                    "peak_lateral_pos": value(pos, peak_lateral_idx),
                    "steer_at_aligned_onset_raw": value(steer, aligned_steer_idx),
                    "steer_at_yaw_onset_raw": value(steer, start),
                    "brake_onset_pos": value(pos, brake_onset_idx),
                    "brake_at_yaw_onset_pct": (
                        value(brake, start) * 100
                        if value(brake, start) is not None else None
                    ),
                    "sustained_throttle_pos": value(pos, throttle_idx),
                    "throttle_at_yaw_event_end_pct": (
                        value(throttle, end) * 100
                        if value(throttle, end) is not None else None
                    ),
                    "samples": end - start + 1,
                }
                output.append(event)

        except Exception as exc:
            errors.append(f"{label}: {type(exc).__name__}: {exc}")

    if not output:
        raise SystemExit("No corner events extracted. Review thresholds and input data.")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)

    print("BARCELONA / DALLARA CORNER-RESPONSE EVENTS")
    print(f"Reference laps selected: {len(selected)}")
    print(f"Laps processed:          {len(lap_counts)}")
    print(f"Recording errors:        {len(errors)}")
    print(f"Detected events:         {len(output)}")
    print(f"Mean events per lap:     {statistics.mean(lap_counts):.2f}")
    print(f"Median events per lap:   {median(lap_counts):.1f}")
    print(f"Yaw signal coverage:     {statistics.mean(signal_coverage)*100:.2f}%")
    print(f"Yaw hysteresis:          ON >= {YAW_ON:.3f}, OFF <= {YAW_OFF:.3f} rad/s")
    print(f"Minimum event duration:  {MIN_EVENT_SAMPLES / NOMINAL_HZ:.2f} s")

    print("\nEVENT COUNTS BY SECTION LABEL")
    section_names = sorted({
        e["section_at_peak_yaw"] or "Unlabelled"
        for e in output
    })
    for name in section_names:
        rows = [e for e in output if (e["section_at_peak_yaw"] or "Unlabelled") == name]
        speeds = [e["min_speed_in_yaw_event_kmh"] for e in rows
                  if e["min_speed_in_yaw_event_kmh"] is not None]
        yaw_peaks = [e["peak_abs_yaw_rate_rad_s"] for e in rows]
        print(
            f"{name:20s} events={len(rows):3d} "
            f"median_min_speed={median(speeds):6.1f} km/h "
            f"median_peak_yaw={median(yaw_peaks):.3f} rad/s"
        )

    print("\nEVENT COUNTS BY DRIVER")
    for driver in sorted({e["driver"] for e in output}):
        rows = [e for e in output if e["driver"] == driver]
        print(f"{driver:20s} events={len(rows):3d}")

    if errors:
        print("\nERRORS")
        for error in errors[:20]:
            print(error)

    print("\nOUTPUT")
    print(OUT_FILE.relative_to(ROOT))
    print("\nNote: these are yaw-response intervals, not verified geometric corners or ideal driving targets.")


if __name__ == "__main__":
    main()
