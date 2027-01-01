from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_braking_events.csv"
OUT = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_zone_event_candidates.csv"

ZONES = [
    ("Z01_Elf_approach", 0.1560, 0.014),
    ("Z02_Repsol_approach", 0.3509, 0.014),
    ("Z03_Seat_approach", 0.4381, 0.014),
    ("Z04_Campsa_early", 0.5347, 0.014),
    ("Z05_Banc_Sabadell", 0.7946, 0.010),
    ("Z06_Europcar_early", 0.8538, 0.010),
    ("Z07_Europcar_late", 0.8842, 0.010),
]

FIELDS = [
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

def number(row, key):
    try:
        x = float(row.get(key, ""))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def main():
    if not EVENTS.exists():
        raise SystemExit(f"Missing event CSV: {EVENTS}")
    with EVENTS.open(newline="", encoding="utf-8-sig") as f:
        events = list(csv.DictReader(f))

    out_rows = []
    print("ALL BRAKING-EVENT CANDIDATES INSIDE EACH ZONE WINDOW")
    print("Multiple events from the same lap are retained. Anchor distance is shown explicitly.\n")
    for zone, anchor, tolerance in ZONES:
        candidates = []
        for e in events:
            p = number(e, "brake_onset_pos")
            if p is not None and abs(p - anchor) <= tolerance:
                r = {
                    "zone_id": zone,
                    "anchor_pos": anchor,
                    "tolerance": tolerance,
                    "anchor_error": abs(p - anchor),
                }
                for k in (
                    "driver",
                    "stint",
                    "recording",
                    "lap",
                    "event_index",
                    "quality",
                ):
                    r[k] = e.get(k, "")
                for k in FIELDS:
                    r[k] = number(e, k)
                candidates.append(r)
        candidates.sort(key=lambda r: (
            r["driver"], r["stint"], int(r["lap"]), r["brake_onset_pos"]
        ))
        out_rows.extend(candidates)

        by_lap = defaultdict(list)
        for r in candidates:
            by_lap[
                (r["driver"], r["stint"], r["recording"], r["lap"])
            ].append(r)

        print(f"\n{zone} | {len(candidates)} candidate events | {len(by_lap)} driver/stint/lap groups")
        print("DRIVER | STINT | LAP | EVENT | ONSET | ΔANCHOR | ENTRY | PEAK | RELEASE | MIN SPEED | MIN POS | THROTTLE")
        for r in candidates:
            print(
                f'{r["driver"]:<16} | {r["stint"]:<14} | {int(r["lap"]):>2} | '
                f'{str(r["event_index"]):>5} | {r["brake_onset_pos"]:.4f} | '
                f'{r["anchor_error"]:.4f} | '
                f'{r["speed_at_brake_onset_kmh"] if r["speed_at_brake_onset_kmh"] is not None else float("nan"):>6.1f} | '
                f'{r["peak_brake_pct"] if r["peak_brake_pct"] is not None else float("nan"):>5.1f}% | '
                f'{r["brake_release_pos"] if r["brake_release_pos"] is not None else float("nan"):.4f} | '
                f'{r["min_speed_kmh_until_next_brake_kmh"] if r["min_speed_kmh_until_next_brake_kmh"] is not None else float("nan"):>7.1f} | '
                f'{r["min_speed_pos_until_next_brake"] if r["min_speed_pos_until_next_brake"] is not None else float("nan"):.4f} | '
                f'{r["throttle_onset_pos_after_brake"] if r["throttle_onset_pos_after_brake"] is not None else float("nan"):.4f}'
            )

    if out_rows:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            writer.writeheader()
            writer.writerows(out_rows)
    print(f"\nWrote: {OUT.relative_to(ROOT)}")
    print("Use event clusters and within-lap sequence to decide zone membership; do not select by nearest anchor alone.")

if __name__ == "__main__":
    main()
