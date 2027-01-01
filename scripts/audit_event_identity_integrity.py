from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_braking_events.csv"
OUT = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_event_identity_audit.csv"

IDENTITY = ("driver", "stint", "lap", "event_index")
CHECK_FIELDS = (
    "brake_onset_pos",
    "brake_release_pos",
    "speed_at_brake_onset_kmh",
    "peak_brake_pct",
)

def numeric(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def main():
    if not INPUT.exists():
        raise SystemExit(f"Missing input file: {INPUT}")

    with INPUT.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    groups = defaultdict(list)
    for row_number, row in enumerate(rows, start=2):
        key = tuple(row.get(k, "").strip() for k in IDENTITY)
        groups[key].append((row_number, row))

    duplicate_groups = {
        key: entries for key, entries in groups.items() if len(entries) > 1
    }

    full_rows = Counter(
        tuple(row.get(k, "") for k in sorted(rows[0].keys()))
        for row in rows
    ) if rows else Counter()

    print("EVENT IDENTITY INTEGRITY AUDIT")
    print(f"Input rows:                  {len(rows)}")
    print(f"Unique identity keys:        {len(groups)}")
    print(f"Duplicate identity groups:   {len(duplicate_groups)}")
    print(f"Rows in duplicate groups:    {sum(len(v) for v in duplicate_groups.values())}")
    print(f"Exact duplicate row copies:  {sum(n - 1 for n in full_rows.values() if n > 1)}")

    out_rows = []
    if duplicate_groups:
        print("\nDUPLICATE IDENTITY GROUPS")
        print("DRIVER | STINT | LAP | EVENT | CSV ROW | ONSET | RELEASE | ENTRY SPEED | PEAK BRAKE")
        for key, entries in sorted(duplicate_groups.items()):
            for row_number, row in entries:
                out = {k: row.get(k, "") for k in IDENTITY}
                out["csv_row_number"] = row_number
                for field in CHECK_FIELDS:
                    out[field] = row.get(field, "")
                out_rows.append(out)
                print(
                    f'{key[0]:<16} | {key[1]:<14} | {key[2]:>3} | {key[3]:>5} | '
                    f'{row_number:>7} | '
                    f'{numeric(row.get("brake_onset_pos"))!s:>8} | '
                    f'{numeric(row.get("brake_release_pos"))!s:>8} | '
                    f'{numeric(row.get("speed_at_brake_onset_kmh"))!s:>11} | '
                    f'{numeric(row.get("peak_brake_pct"))!s:>10}'
                )
    else:
        print("\nNo duplicate (driver, stint, lap, event_index) identities found.")

    # Check whether one event identity is assigned to more than one zone in the
    # candidate export. This is expected if zone windows overlap, but should be
    # explicit rather than mistaken for duplicate source events.
    candidate_path = OUT.parent / "barcelona_dallara_zone_event_candidates.csv"
    if candidate_path.exists():
        with candidate_path.open(newline="", encoding="utf-8-sig") as f:
            candidate_rows = list(csv.DictReader(f))
        zones_by_identity = defaultdict(set)
        for row in candidate_rows:
            key = tuple(row.get(k, "").strip() for k in IDENTITY)
            zones_by_identity[key].add(row.get("zone_id", ""))
        multi_zone = {k: v for k, v in zones_by_identity.items() if len(v) > 1}
        print(f"\nCandidate rows:              {len(candidate_rows)}")
        print(f"Identities in multiple zones:{len(multi_zone):>4}")
        for key, zones in sorted(multi_zone.items()):
            print(f"  {key}: {', '.join(sorted(zones))}")

    if out_rows:
        with OUT.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            writer.writeheader()
            writer.writerows(out_rows)
        print(f"\nDuplicate detail CSV: {OUT.relative_to(ROOT)}")

    print("\nInterpretation:")
    print("- Duplicate identity + different telemetry values means event_index is not a unique key.")
    print("- Duplicate identity + identical values means duplicate rows or repeated export.")
    print("- No duplicates means the earlier apparent repetition needs a different explanation.")
    print("- Do not deduplicate by event_index until this audit is resolved.")

if __name__ == "__main__":
    main()
