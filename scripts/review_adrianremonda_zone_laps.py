from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_reference_zone_per_lap.csv"

ZONES = [
    "Z01_Elf_approach",
    "Z02_Repsol_approach",
    "Z03_Seat_approach",
    "Z04_Campsa_early",
    "Z06_Europcar_early",
    "Z07_Europcar_late",
]
FIELDS = [
    ("brake_onset_pos", "onset"),
    ("speed_at_brake_onset_kmh", "entry"),
    ("peak_brake_pct", "peak_brake"),
    ("brake_release_pos", "release"),
    ("min_speed_kmh_until_next_brake_kmh", "min_speed"),
    ("min_speed_pos_until_next_brake", "min_pos"),
    ("throttle_onset_pos_after_brake", "throttle_on"),
]

def val(row, key):
    try:
        x = float(row.get(key, ""))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def fmt(x, digits=3):
    return "NA" if x is None else f"{x:.{digits}f}"

def main():
    if not INPUT.exists():
        raise SystemExit(f"Missing input: {INPUT}")
    with INPUT.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    print("ADRIANREMONDA LAP-BY-LAP REVIEW")
    print("Purpose: determine whether wide MADs come from isolated laps or systematic differences.")
    print("These are diagnostics, not driver rankings.\n")
    for zone in ZONES:
        selected = [
            r for r in rows
            if r["zone_id"] == zone and r["driver"].strip().lower() == "adrianremonda"
        ]
        selected.sort(key=lambda r: (r["stint"], int(r["lap"])))
        print(f"\n{zone} | {len(selected)} laps")
        print("STINT | LAP | EVENT | ONSET | ENTRY | PEAK BRAKE | RELEASE | MIN SPEED | MIN POS | THROTTLE")
        for r in selected:
            values = [val(r, field) for field, _ in FIELDS]
            print(
                f'{r["stint"]:<16} | {r["lap"]:>3} | {r["event_index"]:>5} | '
                f'{fmt(values[0], 4)} | {fmt(values[1], 1)} | {fmt(values[2], 1)}% | '
                f'{fmt(values[3], 4)} | {fmt(values[4], 1)} | {fmt(values[5], 4)} | '
                f'{fmt(values[6], 4)}'
            )

if __name__ == "__main__":
    main()
