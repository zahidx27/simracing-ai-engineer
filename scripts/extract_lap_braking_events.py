from __future__ import annotations

import csv
import math
import pickle
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "reference" / "assettoCorsaGym" / "data_sets"
LAP_AUDIT = ROOT / "data" / "processed" / "assetto_corsa_gym" / "usable_reference_laps.csv"
SECTIONS_FILE = ROOT / "data" / "sections_barcelona.ini"
OUT_DIR = ROOT / "data" / "processed" / "assetto_corsa_gym"

TRACK = "ks_barcelona-layout_gp"
CAR = "dallara_f317"

# Pedal values are normalized 0..1 in the source pickle.
# 5% catches the initial pedal application; 10% is the firm-braking threshold.
BRAKE_ON = 0.05
BRAKE_OFF = 0.03
THROTTLE_ON = 0.10
MIN_EVENT_SAMPLES = 3
MAX_GAP_SAMPLES = 2
NOMINAL_HZ = 25.0

def fnum(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None

def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None

def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    p = (len(values) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return values[lo] + (values[hi] - values[lo]) * (p - lo)

def load_sections() -> list[dict[str, Any]]:
    import configparser
    if not SECTIONS_FILE.exists():
        return []
    parser = configparser.ConfigParser()
    parser.read(SECTIONS_FILE, encoding="utf-8")
    result = []
    for section_id in parser.sections():
        section = parser[section_id]
        try:
            result.append({
                "id": section_id,
                "name": section.get("TEXT", section_id),
                "start": float(section["IN"]),
                "end": float(section["OUT"]),
            })
        except (KeyError, ValueError):
            continue
    return result

def contains(pos: float, start: float, end: float) -> bool:
    return start <= pos <= end if start <= end else pos >= start or pos <= end

def section_at(pos: float | None, sections: list[dict[str, Any]]) -> str | None:
    if pos is None:
        return None
    for section in sections:
        if contains(pos, section["start"], section["end"]):
            return section["name"]
    return None

def section_for_pos(
    pos: float | None,
    sections: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if pos is None:
        return None
    for section in sections:
        if contains(pos, section["start"], section["end"]):
            return section
    return None

def bridge_short_gaps(active: list[bool], max_gap: int) -> list[bool]:
    result = active[:]
    i = 0
    while i < len(result):
        if result[i]:
            i += 1
            continue
        start = i
        while i < len(result) and not result[i]:
            i += 1
        gap_len = i - start
        left_active = start > 0 and result[start - 1]
        right_active = i < len(result) and result[i]
        if left_active and right_active and gap_len <= max_gap:
            for j in range(start, i):
                result[j] = True
    return result

def find_sustained_throttle(
    throttle: list[float | None],
    start: int,
    end: int,
    threshold: float = THROTTLE_ON,
    consecutive_samples: int = 5,
) -> int | None:
    for i in range(start, end - consecutive_samples + 2):
        window = throttle[i:i + consecutive_samples]
        if all(v is not None and v >= threshold for v in window):
            return i
    return None

def detect_events(samples: list[dict[str, Any]], sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    n = len(samples)
    brake = [fnum(s.get("brakeStatus")) for s in samples]
    speed = [fnum(s.get("speed")) for s in samples]  # m/s
    throttle = [fnum(s.get("accStatus")) for s in samples]
    pos = [fnum(s.get("NormalizedSplinePosition")) for s in samples]

    # Hysteresis: start at 5%, remain active until below 3%.
    active = []
    braking = False
    for value in brake:
        if value is None:
            active.append(False)
            continue
        if not braking and value >= BRAKE_ON:
            braking = True
        elif braking and value <= BRAKE_OFF:
            braking = False
        active.append(braking)

    active = bridge_short_gaps(active, MAX_GAP_SAMPLES)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        start = i
        while i + 1 < n and active[i + 1]:
            i += 1
        end = i
        if end - start + 1 >= MIN_EVENT_SAMPLES:
            runs.append((start, end))
        i += 1

    events = []
    for event_idx, (start, end) in enumerate(runs, 1):
        valid_speed = [
            (i, speed[i])
            for i in range(start, end + 1)
            if speed[i] is not None
        ]
        if not valid_speed:
            continue

        peak_idx = max(
            (i for i in range(start, end + 1) if brake[i] is not None),
            key=lambda i: brake[i],
            default=start,
        )

        # Minimum speed while the brake event is active.
        braking_min_idx, braking_min_speed = min(
            valid_speed,
            key=lambda pair: pair[1],
        )

        # Search after brake release, stopping before the next brake event.
        next_start = runs[event_idx][0] if event_idx < len(runs) else n
        search_end = min(n - 1, next_start - 1)

        post_release = [
            i for i in range(end + 1, search_end + 1)
            if speed[i] is not None
        ]

        post_release_min_idx = None
        post_release_min_speed = None

        if post_release:
            post_release_min_idx = min(
                post_release,
                key=lambda i: speed[i],
            )
            post_release_min_speed = speed[post_release_min_idx]

        # Require five consecutive samples >= 10% throttle.
        sustained_throttle_idx = find_sustained_throttle(
            throttle,
            end + 1,
            search_end,
        )

        # Minimum speed after brake release and before sustained throttle.
        pre_throttle_min_idx = None
        pre_throttle_min_speed = None

        if sustained_throttle_idx is not None:
            pre_throttle_candidates = [
                i for i in range(end + 1, sustained_throttle_idx + 1)
                if speed[i] is not None
            ]

            if pre_throttle_candidates:
                pre_throttle_min_idx = min(
                    pre_throttle_candidates,
                    key=lambda i: speed[i],
                )
                pre_throttle_min_speed = speed[pre_throttle_min_idx]

        # Preserve the original broad metric for backwards compatibility.
        full_window_candidates = [
            i for i in range(start, search_end + 1)
            if speed[i] is not None
        ]

        full_window_min_idx = None
        full_window_min_speed = None

        if full_window_candidates:
            full_window_min_idx = min(
                full_window_candidates,
                key=lambda i: speed[i],
            )
            full_window_min_speed = speed[full_window_min_idx]

        # Use sustained throttle as the throttle-onset event.
        throttle_idx = sustained_throttle_idx

        # Independent corner-bounded metric:
        # use the section containing brake release as the corner boundary.
        release_section = section_for_pos(pos[end], sections)

        bounded_min_idx = None
        bounded_min_speed = None
        bounded_throttle_idx = None
        corner_interval_end_pos = None

        if release_section is not None:
            corner_interval_end_pos = release_section["end"]

            section_end_idx = next(
                (
                    i for i in range(end, n)
                    if pos[i] is not None
                    and pos[i] >= release_section["end"]
                ),
                None,
            )

            if section_end_idx is not None and section_end_idx >= start:
                bounded_candidates = [
                    i for i in range(start, section_end_idx + 1)
                    if speed[i] is not None
                ]

                if bounded_candidates:
                    bounded_min_idx = min(
                        bounded_candidates,
                        key=lambda i: speed[i],
                    )
                    bounded_min_speed = speed[bounded_min_idx]

                bounded_throttle_idx = next(
                    (
                        i for i in range(end + 1, section_end_idx + 1)
                        if throttle[i] is not None
                        and throttle[i] >= THROTTLE_ON
                    ),
                    None,
                )

        start_speed = speed[start]
        end_speed = speed[end]
        peak_brake = brake[peak_idx]
        distance = None
        if pos[start] is not None and pos[end] is not None:
            distance = pos[end] - pos[start]
            if distance < -0.5:
                distance += 1.0

        events.append({
            "event_index": event_idx,
            "start_sample": start,
            "end_sample": end,
            "duration_est_s": (end - start + 1) / NOMINAL_HZ,
            "brake_onset_pos": pos[start],
            "brake_release_pos": pos[end],
            "brake_event_distance_lap_fraction": distance,
            "brake_onset_section": section_at(pos[start], sections),
            "brake_release_section": section_at(pos[end], sections),
            "speed_at_brake_onset_kmh": start_speed * 3.6 if start_speed is not None else None,
            "speed_at_brake_release_kmh": end_speed * 3.6 if end_speed is not None else None,
            "peak_brake_pct": peak_brake * 100 if peak_brake is not None else None,
            "peak_brake_pos": pos[peak_idx],
            "brake_onset_speed_kmh": (
                start_speed * 3.6 if start_speed is not None else None
            ),
            "brake_release_speed_kmh": (
                end_speed * 3.6 if end_speed is not None else None
            ),
            "min_speed_during_braking_kmh": braking_min_speed * 3.6,
            "min_speed_during_braking_pos": pos[braking_min_idx],
            "min_speed_post_release_kmh": (
                post_release_min_speed * 3.6
                if post_release_min_speed is not None else None
            ),
            "min_speed_post_release_pos": (
                pos[post_release_min_idx]
                if post_release_min_idx is not None else None
            ),
            "sustained_throttle_onset_speed_kmh": (
                speed[sustained_throttle_idx] * 3.6
                if sustained_throttle_idx is not None
                and speed[sustained_throttle_idx] is not None
                else None
            ),
            "min_speed_post_release_before_sustained_throttle_kmh": (
                pre_throttle_min_speed * 3.6
                if pre_throttle_min_speed is not None else None
            ),
            "min_speed_post_release_before_sustained_throttle_pos": (
                pos[pre_throttle_min_idx]
                if pre_throttle_min_idx is not None else None
            ),
            "min_speed_kmh_until_next_brake_kmh": (
                full_window_min_speed * 3.6
                if full_window_min_speed is not None else None
            ),
            "min_speed_pos_until_next_brake": (
                pos[full_window_min_idx]
                if full_window_min_idx is not None else None
            ),
            "min_speed_section": (section_at(pos[full_window_min_idx], sections) if full_window_min_idx is not None else None),
            "release_section": (
                release_section["name"] if release_section else None
            ),
            "corner_interval_end_pos": corner_interval_end_pos,
            "min_speed_kmh_in_release_section": (
                bounded_min_speed * 3.6
                if bounded_min_speed is not None else None
            ),
            "min_speed_pos_in_release_section": (
                pos[bounded_min_idx]
                if bounded_min_idx is not None else None
            ),
            "throttle_onset_pos_in_release_section": (
                pos[bounded_throttle_idx]
                if bounded_throttle_idx is not None else None
            ),
            "throttle_onset_pos_after_brake": pos[throttle_idx] if throttle_idx is not None else None,
            "throttle_onset_s_after_brake_release": (
                (throttle_idx - end) / NOMINAL_HZ if throttle_idx is not None else None
            ),
            "throttle_at_brake_release_pct": (
                throttle[end] * 100 if throttle[end] is not None else None
            ),
            "samples": end - start + 1,
            "sustained_throttle_onset_pos": (
                pos[sustained_throttle_idx]
                if sustained_throttle_idx is not None else None
            ),
            "min_speed_kmh_before_sustained_throttle": (
                pre_throttle_min_speed * 3.6
                if pre_throttle_min_speed is not None else None
            ),
            "min_speed_pos_before_sustained_throttle": (
                pos[pre_throttle_min_idx]
                if pre_throttle_min_idx is not None else None
            ),
        })
    return events

def main() -> None:
    if not LAP_AUDIT.exists():
        raise SystemExit(f"Missing lap audit: {LAP_AUDIT}")
    with LAP_AUDIT.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    selected = [
        row for row in rows
        if row["track_layout"] == TRACK
        and row["car"] == CAR
        and row["quality"] in {"strict_clean", "near_clean"}
    ]
    if not selected:
        raise SystemExit("No strict/near-clean Barcelona Dallara laps found.")

    sections = load_sections()
    output: list[dict[str, Any]] = []
    errors: list[str] = []
    seen: set[tuple[str, str]] = set()

    for row in selected:
        key = (row["recording"], row["lap"])
        if key in seen:
            continue
        seen.add(key)
        path = DATA_ROOT / row["track_layout"] / row["car"] / row["stint"] / "laps" / row["recording"]
        try:
            with path.open("rb") as f:
                states = pickle.load(f)["states"]
            lap_num = int(float(row["lap"]))
            samples = [
                s for s in states
                if isinstance(s, dict)
                and fnum(s.get("LapCount")) is not None
                and int(float(s["LapCount"])) == lap_num
            ]
            if len(samples) < 100:
                errors.append(f'{row["recording"]} lap {lap_num}: only {len(samples)} samples')
                continue
            events = detect_events(samples, sections)
            for event in events:
                output.append({
                    "track": TRACK,
                    "car": CAR,
                    "driver": row["driver"],
                    "stint": row["stint"],
                    "recording": row["recording"],
                    "lap": row["lap"],
                    "quality": row["quality"],
                    **event,
                })
        except Exception as exc:
            errors.append(f'{row["recording"]} lap {row["lap"]}: {type(exc).__name__}: {exc}')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    event_path = OUT_DIR / "barcelona_dallara_braking_events.csv"
    summary_path = OUT_DIR / "barcelona_dallara_braking_event_summary.csv"

    fields = list(output[0]) if output else [
        "track", "car", "driver", "stint", "lap", "quality", "event_index",
        "brake_onset_pos", "speed_at_brake_onset_kmh", "peak_brake_pct"
    ]
    with event_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)

    # Bin events by onset location in 0.02 lap-fraction windows. These bins
    # are discovery aids, not named corners or fixed braking targets.
    bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in output:
        p = fnum(event["brake_onset_pos"])
        if p is not None:
            bins[int(p / 0.02)].append(event)

    summary = []
    for bin_id, events in sorted(bins.items()):
        def vals(field: str) -> list[float]:
            return [x for e in events if (x := fnum(e.get(field))) is not None]
        positions = vals("brake_onset_pos")
        speeds = vals("speed_at_brake_onset_kmh")
        peaks = vals("peak_brake_pct")
        mins = vals("min_speed_kmh_until_next_brake_kmh")
        drivers = sorted({e["driver"] for e in events})
        summary.append({
            "position_bin_start": bin_id * 0.02,
            "position_bin_end": (bin_id + 1) * 0.02,
            "events": len(events),
            "drivers": len(drivers),
            "driver_names": ";".join(drivers),
            "median_brake_onset_pos": median(positions),
            "onset_pos_p25": quantile(positions, 0.25),
            "onset_pos_p75": quantile(positions, 0.75),
            "median_speed_at_onset_kmh": median(speeds),
            "median_peak_brake_pct": median(peaks),
            "median_min_speed_kmh": median(mins),
        })
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]) if summary else [
            "position_bin_start", "position_bin_end", "events", "drivers"
        ])
        writer.writeheader()
        writer.writerows(summary)

    print("LAP-LEVEL BRAKING EVENT EXTRACTION")
    print(f"Reference laps selected: {len(selected)}")
    print(f"Unique recording/lap pairs: {len(seen)}")
    print(f"Recording errors: {len(errors)}")
    print(f"Braking events detected: {len(output)}")
    print(f"Nominal sampling assumption: {NOMINAL_HZ:.0f} Hz (duration estimates only)")
    print(f"Brake hysteresis: ON >= {BRAKE_ON*100:.0f}%, OFF <= {BRAKE_OFF*100:.0f}%")
    print("\nEVENT DISTRIBUTION BY TRACK-POSITION BIN")
    for row in summary:
        print(
            f'{row["position_bin_start"]:.2f}-{row["position_bin_end"]:.2f}: '
            f'{row["events"]} events, {row["drivers"]} drivers, '
            f'onset={row["median_brake_onset_pos"]:.4f}, '
            f'speed={row["median_speed_at_onset_kmh"]:.1f} km/h, '
            f'peak={row["median_peak_brake_pct"]:.1f}%'
        )
    if errors:
        print("\nERRORS")
        for error in errors[:20]:
            print(error)
    print("\nOUTPUTS")
    print(event_path.relative_to(ROOT))
    print(summary_path.relative_to(ROOT))
    print("\nNote: positions and speeds are observed human-driving data, not ideal targets.")
    print("Minimum speed is searched until the next braking event; it is not guaranteed to be the geometric apex.")

if __name__ == "__main__":
    main()
