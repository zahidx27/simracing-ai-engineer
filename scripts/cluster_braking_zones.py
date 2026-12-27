from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_braking_events.csv"
OUT = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_braking_zone_candidates.csv"

# Nearby event onsets are grouped into one candidate braking zone.
# 0.012 lap fraction is ~1.2% of a lap, not a fixed distance.
MAX_GAP = 0.012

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
    if not INPUT.exists():
        raise SystemExit(f"Missing input: {INPUT}")
    with INPUT.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    valid = [r for r in rows if num(r, "brake_onset_pos") is not None]
    valid.sort(key=lambda r: num(r, "brake_onset_pos"))

    # 1-D spatial clustering; each cluster is a contiguous run of nearby
    # event onsets. This is a discovery aid, not a corner classifier.
    clusters = []
    for row in valid:
        p = num(row, "brake_onset_pos")
        # Use maximum cluster diameter rather than distance from the previous
        # event. This prevents chaining two distinct braking zones together.
        if not clusters or p - num(clusters[-1][0], "brake_onset_pos") > MAX_GAP:
            clusters.append([row])
        else:
            clusters[-1].append(row)

    output = []
    for idx, cluster in enumerate(clusters, 1):
        def values(key):
            return [v for r in cluster if (v := num(r, key)) is not None]
        laps = {(r["stint"], r["lap"]) for r in cluster}
        drivers = sorted({r["driver"] for r in cluster})
        stints = sorted({r["stint"] for r in cluster})
        positions = values("brake_onset_pos")
        speeds = values("speed_at_brake_onset_kmh")
        peaks = values("peak_brake_pct")
        durations = values("duration_est_s")
        mins = values("min_speed_kmh_until_next_brake_kmh")
        output.append({
            "zone_id": f"BZ{idx:02d}",
            "onset_pos_median": med(positions),
            "onset_pos_p25": q(positions, .25),
            "onset_pos_p75": q(positions, .75),
            "event_count": len(cluster),
            "unique_laps": len(laps),
            "unique_drivers": len(drivers),
            "drivers": ";".join(drivers),
            "stint_count": len(stints),
            "median_onset_speed_kmh": med(speeds),
            "onset_speed_p25_kmh": q(speeds, .25),
            "onset_speed_p75_kmh": q(speeds, .75),
            "median_peak_brake_pct": med(peaks),
            "median_event_duration_est_s": med(durations),
            "median_min_speed_kmh": med(mins),
            "min_speed_p25_kmh": q(mins, .25),
            "min_speed_p75_kmh": q(mins, .75),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = list(output[0]) if output else ["zone_id", "event_count"]
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)

    print("BRAKING-ZONE CANDIDATE CLUSTERING")
    print(f"Input events: {len(valid)}")
    print(f"Spatial merge threshold: {MAX_GAP:.3f} lap fraction")
    print(f"Candidate zones: {len(output)}")
    print("\nZONE | ONSET POSITION (IQR) | EVENTS | LAPS | DRIVERS | SPEED | PEAK BRAKE")
    for r in output:
        print(
            f'{r["zone_id"]:>4} | {r["onset_pos_median"]:.4f} '
            f'[{r["onset_pos_p25"]:.4f}, {r["onset_pos_p75"]:.4f}] | '
            f'{r["event_count"]:>3} | {r["unique_laps"]:>3} | '
            f'{r["unique_drivers"]:>2} | {r["median_onset_speed_kmh"]:.1f} km/h | '
            f'{r["median_peak_brake_pct"]:.1f}%'
        )
    print("\nOUTPUT")
    print(OUT.relative_to(ROOT))
    print("\nInterpretation: clusters are candidate zones, not optimal braking references.")
    print("A zone supported by multiple drivers and repeated laps is stronger evidence than a one-off event.")

if __name__ == "__main__":
    main()
