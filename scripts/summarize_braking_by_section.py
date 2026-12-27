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
OUT = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_section_braking_summary.csv"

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
    z = (len(xs) - 1) * p
    lo, hi = math.floor(z), math.ceil(z)
    return xs[lo] + (xs[hi] - xs[lo]) * (z - lo)

def load_sections():
    cfg = configparser.ConfigParser()
    cfg.read(SECTIONS, encoding="utf-8")
    sections = []
    for sid in cfg.sections():
        sec = cfg[sid]
        try:
            sections.append({
                "id": sid,
                "name": sec.get("TEXT", sid),
                "start": float(sec["IN"]),
                "end": float(sec["OUT"]),
            })
        except (KeyError, ValueError):
            continue
    return sorted(sections, key=lambda x: x["start"])

def in_section(p, s):
    return s["start"] <= p <= s["end"] if s["start"] <= s["end"] else p >= s["start"] or p <= s["end"]

def assign_section(p, sections):
    # Prefer the section containing the onset. If onset occurs in the gap
    # before a named section, assign it to the next section being approached.
    for s in sections:
        if in_section(p, s):
            return s
    for s in sections:
        if s["start"] >= p:
            return s
    return sections[0] if sections else None

def main():
    if not EVENTS.exists():
        raise SystemExit(f"Missing events CSV: {EVENTS}")
    if not SECTIONS.exists():
        raise SystemExit(f"Missing sections file: {SECTIONS}")
    sections = load_sections()
    with EVENTS.open(newline="", encoding="utf-8-sig") as f:
        events = list(csv.DictReader(f))

    groups = defaultdict(list)
    for e in events:
        p = num(e, "brake_onset_pos")
        if p is None:
            continue
        sec = assign_section(p, sections)
        if sec is not None:
            groups[(sec["id"], sec["name"])].append(e)

    out_rows = []
    print("SECTION-ASSOCIATED BRAKING ANALYSIS")
    print("Assignment: event onset inside section, otherwise next section ahead")
    print("These are observed brake applications, not ideal braking targets.\n")
    print("SECTION | EVENTS | LAPS | DRIVERS | ONSET POSITION (IQR) | SPEED | PEAK BRAKE")
    for sec in sections:
        group = groups.get((sec["id"], sec["name"]), [])
        if not group:
            print(f'{sec["name"]:<20} |   0 |   0 |   0 | — | — | —')
            continue
        def vals(key):
            return [x for e in group if (x := num(e, key)) is not None]
        lap_ids = {(e["stint"], e["lap"]) for e in group}
        drivers = sorted({e["driver"] for e in group})
        pos, speed, peak, mins = (
            vals("brake_onset_pos"),
            vals("speed_at_brake_onset_kmh"),
            vals("peak_brake_pct"),
            vals("min_speed_kmh_until_next_brake_kmh"),
        )
        row = {
            "section_id": sec["id"],
            "section": sec["name"],
            "section_start": sec["start"],
            "section_end": sec["end"],
            "events": len(group),
            "unique_laps": len(lap_ids),
            "unique_drivers": len(drivers),
            "drivers": ";".join(drivers),
            "onset_pos_median": med(pos),
            "onset_pos_p25": q(pos, .25),
            "onset_pos_p75": q(pos, .75),
            "onset_speed_median_kmh": med(speed),
            "onset_speed_p25_kmh": q(speed, .25),
            "onset_speed_p75_kmh": q(speed, .75),
            "peak_brake_median_pct": med(peak),
            "minimum_speed_median_kmh": med(mins),
        }
        out_rows.append(row)
        print(
            f'{sec["name"]:<20} | {len(group):>3} | {len(lap_ids):>3} | '
            f'{len(drivers):>2} | {med(pos):.4f} '
            f'[{q(pos,.25):.4f}, {q(pos,.75):.4f}] | '
            f'{med(speed):.1f} km/h | {med(peak):.1f}%'
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = list(out_rows[0]) if out_rows else []
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\nOutput: {OUT.relative_to(ROOT)}")
    print("\nNote: events are assigned by onset position; repeated pedal applications can still occur within one section.")

if __name__ == "__main__":
    main()
