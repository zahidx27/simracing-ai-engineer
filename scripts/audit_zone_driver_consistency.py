from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "assetto_corsa_gym" / "barcelona_dallara_reference_zone_per_lap.csv"
OUT_DIR = ROOT / "data" / "processed" / "assetto_corsa_gym"
DRIVER_OUT = OUT_DIR / "barcelona_dallara_zone_driver_consistency.csv"
STABILITY_OUT = OUT_DIR / "barcelona_dallara_zone_stability.csv"

METRICS = {
    "brake_onset_pos": "onset position",
    "speed_at_brake_onset_kmh": "entry speed km/h",
    "peak_brake_pct": "peak brake %",
    "brake_release_pos": "release position",
    "min_speed_kmh_until_next_brake_kmh": "post-event minimum speed km/h",
    "throttle_onset_pos_after_brake": "throttle onset position",
}

def num(row, key):
    try:
        x = float(row.get(key, ""))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def med(xs):
    return statistics.median(xs) if xs else None

def mad(xs):
    m = med(xs)
    return med([abs(x - m) for x in xs]) if xs else None

def q(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    z = (len(xs) - 1) * p
    lo, hi = math.floor(z), math.ceil(z)
    return xs[lo] + (xs[hi] - xs[lo]) * (z - lo)

def main():
    if not INPUT.exists():
        raise SystemExit(f"Missing input: {INPUT}")
    with INPUT.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    groups = defaultdict(list)
    for row in rows:
        groups[(row["zone_id"], row["driver"])].append(row)

    driver_rows = []
    zone_groups = defaultdict(list)
    for (zone, driver), lap_rows in sorted(groups.items()):
        result = {
            "zone_id": zone,
            "driver": driver,
            "laps": len(lap_rows),
        }
        for field, label in METRICS.items():
            vals = [v for r in lap_rows if (v := num(r, field)) is not None]
            result[f"{field}_median"] = med(vals)
            result[f"{field}_mad"] = mad(vals)
            result[f"{field}_p25"] = q(vals, .25)
            result[f"{field}_p75"] = q(vals, .75)
        driver_rows.append(result)
        zone_groups[zone].append(result)

    stability_rows = []
    print("PER-DRIVER REFERENCE CONSISTENCY")
    print("MAD = median absolute deviation; lower values indicate tighter repeatability.")
    print("\nZONE | DRIVER | LAPS | ONSET MEDIAN ± MAD | ENTRY SPEED MEDIAN ± MAD | MIN SPEED MEDIAN ± MAD")
    for r in driver_rows:
        print(
            f'{r["zone_id"]:<22} | {r["driver"]:<16} | {r["laps"]:>2} | '
            f'{r["brake_onset_pos_median"]:.4f} ± {r["brake_onset_pos_mad"]:.4f} | '
            f'{r["speed_at_brake_onset_kmh_median"]:.1f} ± {r["speed_at_brake_onset_kmh_mad"]:.1f} | '
            f'{r["min_speed_kmh_until_next_brake_kmh_median"]:.1f} ± '
            f'{r["min_speed_kmh_until_next_brake_kmh_mad"]:.1f}'
        )

    print("\nCROSS-DRIVER SPREAD")
    print("ZONE | DRIVERS | ONSET MEDIAN SPREAD | ENTRY SPEED MEDIAN SPREAD | MIN SPEED MEDIAN SPREAD")
    for zone, ds in sorted(zone_groups.items()):
        def driver_medians(field):
            return [x[f"{field}_median"] for x in ds if x.get(f"{field}_median") is not None]
        onset = driver_medians("brake_onset_pos")
        entry = driver_medians("speed_at_brake_onset_kmh")
        minimum = driver_medians("min_speed_kmh_until_next_brake_kmh")
        onset_spread = max(onset) - min(onset) if onset else None
        entry_spread = max(entry) - min(entry) if entry else None
        min_spread = max(minimum) - min(minimum) if minimum else None
        row = {
            "zone_id": zone,
            "driver_count": len(ds),
            "total_laps": sum(x["laps"] for x in ds),
            "onset_driver_median_spread": onset_spread,
            "entry_speed_driver_median_spread_kmh": entry_spread,
            "minimum_speed_driver_median_spread_kmh": min_spread,
        }
        stability_rows.append(row)
        print(
            f'{zone:<22} | {len(ds):>2} | '
            f'{onset_spread:.4f} lap | {entry_spread:.1f} km/h | {min_spread:.1f} km/h'
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with DRIVER_OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(driver_rows[0]) if driver_rows else [])
        w.writeheader()
        w.writerows(driver_rows)
    with STABILITY_OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stability_rows[0]) if stability_rows else [])
        w.writeheader()
        w.writerows(stability_rows)

    print("\nOUTPUTS")
    print(DRIVER_OUT.relative_to(ROOT))
    print(STABILITY_OUT.relative_to(ROOT))
    print("\nDo not rank drivers by these values: no skill labels or controlled conditions are available.")
    print("A large cross-driver spread means build driver-specific baselines, not that one driver is worse.")

if __name__ == "__main__":
    main()
