from __future__ import annotations

import configparser
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_braking_events.csv"
SECTIONS = ROOT / "data" / "sections_barcelona.ini"
OUT_DIR = ROOT / "data" / "processed" / "assetto_corsa_gym"
PER_LAP_OUT = OUT_DIR / "barcelona_dallara_section_braking_per_lap.csv"
SUMMARY_OUT = OUT_DIR / "barcelona_dallara_section_braking_per_lap_summary.csv"

def val(row, key):
    try:
        x = float(row.get(key, ""))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def med(xs):
    return statistics.median(xs) if xs else None

def quantile(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    x = (len(xs) - 1) * p
    lo, hi = math.floor(x), math.ceil(x)
    return xs[lo] + (xs[hi] - xs[lo]) * (x - lo)

def load_sections():
    cfg = configparser.ConfigParser()
    cfg.read(SECTIONS, encoding="utf-8")
    result = []
    for sid in cfg.sections():
        s = cfg[sid]
        result.append({
            "id": sid, "name": s.get("TEXT", sid),
            "start": float(s["IN"]), "end": float(s["OUT"])
        })
    return sorted(result, key=lambda s: s["start"])

def contains(p, s):
    return s["start"] <= p <= s["end"] if s["start"] <= s["end"] else p >= s["start"] or p <= s["end"]

def assign(p, sections):
    for s in sections:
        if contains(p, s):
            return s
    for s in sections:
        if s["start"] >= p:
            return s
    return sections[0]

def main():
    with EVENTS.open(newline="", encoding="utf-8-sig") as f:
        events = list(csv.DictReader(f))
    sections = load_sections()

    grouped = defaultdict(list)
    for e in events:
        p = val(e, "brake_onset_pos")
        if p is None:
            continue
        s = assign(p, sections)
        grouped[(s["id"], e["stint"], e["lap"])].append(e)

    per_lap = []
    by_section = defaultdict(list)
    for (sid, stint, lap), es in grouped.items():
        s = next(x for x in sections if x["id"] == sid)
        es.sort(key=lambda e: val(e, "brake_onset_pos") or 0.0)
        positions = [val(e, "brake_onset_pos") for e in es]
        positions = [x for x in positions if x is not None]
        speeds = [val(e, "speed_at_brake_onset_kmh") for e in es]
        speeds = [x for x in speeds if x is not None]
        peaks = [val(e, "peak_brake_pct") for e in es]
        peaks = [x for x in peaks if x is not None]
        # Earliest event is the first detected application in this assigned
        # section approach. Keep strongest event separately for diagnostics.
        earliest = es[0]
        strongest = max(es, key=lambda e: val(e, "peak_brake_pct") or -1)
        row = {
            "section_id": sid,
            "section": s["name"],
            "stint": stint,
            "lap": lap,
            "driver": es[0]["driver"],
            "events_in_section_lap": len(es),
            "first_brake_onset_pos": val(earliest, "brake_onset_pos"),
            "first_brake_onset_speed_kmh": val(earliest, "speed_at_brake_onset_kmh"),
            "strongest_event_onset_pos": val(strongest, "brake_onset_pos"),
            "strongest_event_peak_brake_pct": val(strongest, "peak_brake_pct"),
            "onset_pos_min": min(positions) if positions else None,
            "onset_pos_max": max(positions) if positions else None,
            "onset_speed_median_kmh": med(speeds),
        }
        per_lap.append(row)
        by_section[sid].append(row)

    per_lap.sort(key=lambda r: (next(i for i,s in enumerate(sections) if s["id"] == r["section_id"]), r["stint"], int(r["lap"])))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with PER_LAP_OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_lap[0]) if per_lap else [])
        w.writeheader()
        w.writerows(per_lap)

    summary = []
    print("PER-LAP BRAKING DISTRIBUTION")
    print("Each row below represents one lap's event group for the assigned section.")
    print("First onset is reported separately from the strongest pedal application.\n")
    print("SECTION | LAP GROUPS | MULTI-EVENT LAPS | FIRST-ONSET POSITION IQR | FIRST SPEED")
    for s in sections:
        rows = by_section.get(s["id"], [])
        if not rows:
            print(f'{s["name"]:<20} | 0')
            continue
        first_pos = [r["first_brake_onset_pos"] for r in rows if r["first_brake_onset_pos"] is not None]
        first_speed = [r["first_brake_onset_speed_kmh"] for r in rows if r["first_brake_onset_speed_kmh"] is not None]
        multi = sum(r["events_in_section_lap"] > 1 for r in rows)
        drivers = sorted({r["driver"] for r in rows})
        summary.append({
            "section_id": s["id"], "section": s["name"],
            "lap_groups": len(rows),
            "multi_event_laps": multi,
            "drivers": ";".join(drivers),
            "first_onset_pos_median": med(first_pos),
            "first_onset_pos_p25": quantile(first_pos, .25),
            "first_onset_pos_p75": quantile(first_pos, .75),
            "first_onset_speed_median_kmh": med(first_speed),
            "first_onset_speed_p25_kmh": quantile(first_speed, .25),
            "first_onset_speed_p75_kmh": quantile(first_speed, .75),
        })
        print(
            f'{s["name"]:<20} | {len(rows):>3} | {multi:>3} | '
            f'{med(first_pos):.4f} [{quantile(first_pos,.25):.4f}, {quantile(first_pos,.75):.4f}] | '
            f'{med(first_speed):.1f} km/h'
        )

    with SUMMARY_OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]) if summary else [])
        w.writeheader()
        w.writerows(summary)

    print("\nOUTPUTS")
    print(PER_LAP_OUT.relative_to(ROOT))
    print(SUMMARY_OUT.relative_to(ROOT))
    print("\nCaution: this still uses the existing next-section assignment. The per-lap view exposes repeated events; it does not yet prove each event belongs to that corner.")

if __name__ == "__main__":
    main()
