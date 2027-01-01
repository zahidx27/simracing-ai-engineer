from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "processed" / "assetto_corsa_gym"
EVENTS = BASE / "barcelona_dallara_braking_events.csv"
CANDIDATES = BASE / "barcelona_dallara_zone_event_candidates.csv"
OUT = BASE / "barcelona_dallara_event_identity_audit_v2.csv"

BASE_IDENTITY = ("driver", "stint", "lap", "event_index")
CHECK_FIELDS = (
    "brake_onset_pos",
    "brake_release_pos",
    "speed_at_brake_onset_kmh",
    "peak_brake_pct",
)

def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or [], list(reader)

def key_for(row, fields):
    return tuple((row.get(field) or "").strip() for field in fields)

def main():
    if not EVENTS.exists():
        raise SystemExit(f"Missing input file: {EVENTS}")

    fields, rows = read_csv(EVENTS)
    missing = [field for field in BASE_IDENTITY if field not in fields]
    if missing:
        raise SystemExit(f"Event CSV missing required columns: {missing}\nFound: {fields}")

    # Recording identity is essential: lap and event indices may restart in
    # separate pickle recordings belonging to the same driver/stint.
    recording_field = next(
        (name for name in ("recording", "recording_file", "source_recording")
         if name in fields),
        None,
    )
    if recording_field is None:
        print("WARNING: no recording filename column found.")
        identity = BASE_IDENTITY
    else:
        identity = ("driver", "stint", recording_field, "lap", "event_index")

    groups = defaultdict(list)
    for line, row in enumerate(rows, start=2):
        groups[key_for(row, identity)].append((line, row))

    duplicates = {key: entries for key, entries in groups.items() if len(entries) > 1}
    exact_rows = Counter(
        tuple(row.get(field, "") for field in fields)
        for row in rows
    )

    print("EVENT IDENTITY INTEGRITY AUDIT V2")
    print(f"Input:                       {EVENTS.relative_to(ROOT)}")
    print(f"Rows:                        {len(rows)}")
    print(f"Identity fields:             {', '.join(identity)}")
    print(f"Unique identity keys:        {len(groups)}")
    print(f"Duplicate identity groups:   {len(duplicates)}")
    print(f"Rows in duplicate groups:    {sum(map(len, duplicates.values()))}")
    print(f"Exact duplicate row copies:  {sum(n - 1 for n in exact_rows.values() if n > 1)}")

    output = []
    if duplicates:
        print("\nDUPLICATES AFTER RECORDING-AWARE GROUPING")
        for key, entries in sorted(duplicates.items()):
            print(f"\nKEY: {key}")
            for line, row in entries:
                print(
                    f"  CSV row {line}: "
                    + ", ".join(f"{field}={row.get(field, '')}" for field in CHECK_FIELDS)
                )
                item = {field: row.get(field, "") for field in identity}
                item["csv_row_number"] = line
                for field in CHECK_FIELDS:
                    item[field] = row.get(field, "")
                output.append(item)
    else:
        print("\nNo duplicate event identities remain after including recording identity.")

    # Independently check candidate-zone assignment using the same identity.
    if CANDIDATES.exists():
        candidate_fields, candidate_rows = read_csv(CANDIDATES)
        if all(field in candidate_fields for field in identity):
            zone_field = next((f for f in ("zone_id", "zone") if f in candidate_fields), None)
            if zone_field:
                zones = defaultdict(set)
                for row in candidate_rows:
                    zones[key_for(row, identity)].add((row.get(zone_field) or "").strip())
                multi = {key: value for key, value in zones.items() if len(value) > 1}
                print(f"\nCandidate rows:              {len(candidate_rows)}")
                print(f"Recording-aware events in multiple zones: {len(multi)}")
                for key, values in sorted(multi.items()):
                    print(f"  {key}: {', '.join(sorted(values))}")
            else:
                print("\nCandidate CSV has no zone identifier column; skipped zone overlap check.")
        else:
            print("\nCandidate CSV lacks one or more identity columns; skipped zone overlap check.")

    if output:
        with OUT.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)
        print(f"\nDuplicate detail CSV: {OUT.relative_to(ROOT)}")

    print("\nInterpretation:")
    print("- Zero duplicates here means the earlier collisions were separate recordings.")
    print("- Remaining duplicates with different metrics indicate event_index collisions within a recording/lap.")
    print("- Multi-zone assignment is a separate zone-window issue, not an event-ID issue.")

if __name__ == "__main__":
    main()
