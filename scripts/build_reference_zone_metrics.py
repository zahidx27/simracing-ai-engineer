from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_braking_events.csv"
OUT_DIR = ROOT / "data" / "processed" / "assetto_corsa_gym"
PER_LAP_OUT = OUT_DIR / "barcelona_dallara_reference_zone_per_lap.csv"
SUMMARY_OUT = OUT_DIR / "barcelona_dallara_reference_zone_summary.csv"

# Anchors are empirical centres from the current 31-lap event distribution.
# Windows are deliberately broad enough to absorb normal driver variation.
# They are NOT braking targets and must be revisited after reviewing output.
ZONES = [
    ("Z01_Elf_approach", 0.1560, 0.014),
    ("Z02_Repsol_approach", 0.3509, 0.014),
    ("Z03_Seat_approach", 0.4381, 0.014),
    ("Z04_Campsa_early", 0.5347, 0.014),
    ("Z05_Banc_Sabadell", 0.7946, 0.010),
    ("Z06_Europcar_early", 0.8538, 0.010),
    ("Z07_Europcar_late", 0.8842, 0.010),
]

METRICS = [
    "brake_onset_pos",
    "brake_release_pos",
    "speed_at_brake_onset_kmh",
    "speed_at_brake_release_kmh",
    "peak_brake_pct",
    "min_speed_kmh_until_next_brake_kmh",
    "min_speed_pos_until_next_brake",
    "throttle_onset_pos_after_brake",
    "throttle_onset_s_after_brake_release",
]

def num(row, key):
    try:
        x = float(row.get(key, ""))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def med(xs):
    return statistics.median(xs) if xs else None

def q(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    x = (len(xs) - 1) * p
    lo, hi = math.floor(x), math.ceil(x)
    return xs[lo] + (xs[hi] - xs[lo]) * (x - lo)

def main():
    if not EVENTS.exists():
        raise SystemExit(f"Missing event file: {EVENTS}")
    with EVENTS.open(newline="", encoding="utf-8-sig") as f:
        events = list(csv.DictReader(f))

    per_lap = []
    zone_events = defaultdict(list)
    for zone_id, anchor, tolerance in ZONES:
        candidates = [
            e for e in events
            if (p := num(e, "brake_onset_pos")) is not None
            and abs(p - anchor) <= tolerance
        ]
        # Keep at most one event per recording/lap: the event nearest the
        # anchor. This prevents multiple pedal applications on one lap from
        # overweighting the reference distribution.
        by_lap = defaultdict(list)
        for e in candidates:
            by_lap[(e["stint"], e["lap"])].append(e)
        selected = []
        for lap_key, lap_events in by_lap.items():
            chosen = min(
                lap_events,
                key=lambda e: abs((num(e, "brake_onset_pos") or 0.0) - anchor)
            )
            selected.append(chosen)
            zone_events[zone_id].append(chosen)
            row = {
                "zone_id": zone_id,
                "anchor_pos": anchor,
                "stint": chosen["stint"],
                "lap": chosen["lap"],
                "driver": chosen["driver"],
                "quality": chosen["quality"],
                "event_index": chosen["event_index"],
                "anchor_error": abs((num(chosen, "brake_onset_pos") or 0.0) - anchor),
            }
            for metric in METRICS:
                row[metric] = num(chosen, metric)
            per_lap.append(row)

    per_lap.sort(key=lambda r: (r["zone_id"], r["driver"], r["stint"], int(r["lap"])))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with PER_LAP_OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_lap[0]) if per_lap else [])
        w.writeheader()
        w.writerows(per_lap)

    summary = []
    print("REFERENCE BRAKING-ZONE METRICS")
    print("One selected event per lap per candidate zone; nearest event to empirical anchor.")
    print("Values are descriptive human-data distributions, not ideal targets.\n")
    print("ZONE | LAPS | DRIVERS | BRAKE ONSET | ENTRY SPEED | PEAK BRAKE | MIN SPEED | THROTTLE ON")
    for zone_id, anchor, tolerance in ZONES:
        rows = zone_events[zone_id]
        drivers = sorted({e["driver"] for e in rows})
        def values(field):
            return [v for e in rows if (v := num(e, field)) is not None]
        fields = {
            "brake_onset_pos": values("brake_onset_pos"),
            "speed_at_brake_onset_kmh": values("speed_at_brake_onset_kmh"),
            "peak_brake_pct": values("peak_brake_pct"),
            "min_speed_kmh_until_next_brake_kmh": values("min_speed_kmh_until_next_brake_kmh"),
            "throttle_onset_pos_after_brake": values("throttle_onset_pos_after_brake"),
            "brake_release_pos": values("brake_release_pos"),
            "speed_at_brake_release_kmh": values("speed_at_brake_release_kmh"),
            "throttle_onset_s_after_brake_release": values("throttle_onset_s_after_brake_release"),
        }
        row = {
            "zone_id": zone_id,
            "anchor_pos": anchor,
            "lap_count": len(rows),
            "driver_count": len(drivers),
            "drivers": ";".join(drivers),
        }
        for field, vals in fields.items():
            row[f"{field}_median"] = med(vals)
            row[f"{field}_p25"] = q(vals, .25)
            row[f"{field}_p75"] = q(vals, .75)
        summary.append(row)
        print(
            f'{zone_id:<22} | {len(rows):>2} | {len(drivers):>2} | '
            f'{med(fields["brake_onset_pos"]):.4f} | '
            f'{med(fields["speed_at_brake_onset_kmh"]):.1f} km/h | '
            f'{med(fields["peak_brake_pct"]):.1f}% | '
            f'{med(fields["min_speed_kmh_until_next_brake_kmh"]):.1f} km/h | '
            f'{med(fields["throttle_onset_pos_after_brake"]):.4f}'
            if fields["throttle_onset_pos_after_brake"] else
            f'{zone_id:<22} | {len(rows):>2} | {len(drivers):>2} | insufficient metrics'
        )

    with SUMMARY_OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]) if summary else [])
        w.writeheader()
        w.writerows(summary)

    print("\nOUTPUTS")
    print(PER_LAP_OUT.relative_to(ROOT))
    print(SUMMARY_OUT.relative_to(ROOT))
    print("\nCoverage matters: zones with low lap or driver counts are not stable references.")
    print("Minimum speed is still the extractor's post-event minimum, not a confirmed geometric apex.")

if __name__ == "__main__":
    main()
