from __future__ import annotations

import csv
import math
import pickle
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "reference" / "assettoCorsaGym"
AUDIT_ROOT = ROOT / "data" / "processed" / "assetto_corsa_gym"
LAP_AUDIT = AUDIT_ROOT / "usable_reference_laps.csv"

TARGET_TRACK = "ks_barcelona-layout_gp"
TARGET_CAR = "dallara_f317"

CHANNELS = [
    "speed", "brakeStatus", "accStatus", "steerAngle",
    "accelX", "accelY", "yaw", "angular_velocity_y",
    "SlipAngle_fl", "SlipAngle_fr", "SlipAngle_rl", "SlipAngle_rr",
    "tyre_slip_ratio_fl", "tyre_slip_ratio_fr",
    "tyre_slip_ratio_rl", "tyre_slip_ratio_rr",
    "NormalizedSplinePosition", "currentTime", "LapDist",
]

def number(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None

def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)

def fmt(x: float | None, digits: int = 4) -> str:
    return "-" if x is None else f"{x:.{digits}f}"

def main() -> None:
    if not LAP_AUDIT.exists():
        raise SystemExit(
            f"Missing {LAP_AUDIT}. Run build_driver_reference_report.py first."
        )

    with LAP_AUDIT.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    selected = [
        row for row in rows
        if row.get("track_layout") == TARGET_TRACK
        and row.get("car") == TARGET_CAR
        and row.get("quality") in {"strict_clean", "near_clean"}
    ]
    if not selected:
        raise SystemExit("No strict/near-clean Barcelona Dallara laps found.")

    lap_results: list[dict[str, Any]] = []
    channel_values: dict[str, list[float]] = {c: [] for c in CHANNELS}
    channel_missing: Counter[str] = Counter()
    channel_total: Counter[str] = Counter()
    lap_load_errors: list[str] = []
    lapcount_mismatches: list[str] = []

    for row in selected:
        # usable_reference_laps.csv stores the recording basename and its
        # directory components separately; it does not contain recording_path.
        relative = (
            Path("data_sets")
            / row["track_layout"]
            / row["car"]
            / row["stint"]
            / "laps"
            / row["recording"]
        )
        pkl_path = DATA_ROOT / relative
        label = f'{row["recording"]} lap={row["lap"]}'
        if not pkl_path.exists():
            lap_load_errors.append(f"{label}: file not found: {pkl_path}")
            continue

        try:
            with pkl_path.open("rb") as f:
                payload = pickle.load(f)
            states = payload["states"]
            target_lap = int(float(row["lap"]))
            lap_states = [
                s for s in states
                if isinstance(s, dict)
                and number(s.get("LapCount")) is not None
                and int(float(s["LapCount"])) == target_lap
            ]
            # Audit lap IDs are expected to correspond to LapCount. Do not
            # silently fall back to another lap if the IDs do not match.
            if len(lap_states) < 100:
                lapcount_mismatches.append(
                    f"{label}: found {len(lap_states)} states for LapCount={target_lap}"
                )
                continue

            values: dict[str, list[float]] = {c: [] for c in CHANNELS}
            for state in lap_states:
                for channel in CHANNELS:
                    channel_total[channel] += 1
                    x = number(state.get(channel))
                    if x is None:
                        channel_missing[channel] += 1
                    else:
                        values[channel].append(x)
                        channel_values[channel].append(x)

            # The upstream converter downsamples 50 Hz MoTeC data to 25 Hz.
            # currentTime is copied from MoTeC's "lap time" channel; it is not
            # a trustworthy cumulative per-sample clock in these pickles.
            # Therefore do not difference currentTime to infer sample timing.
            nominal_dt_s = 1.0 / 25.0
            nominal_dt_ms = nominal_dt_s * 1000.0
            duplicate = 0
            backwards = 0
            bad = 0

            pos = values["NormalizedSplinePosition"]
            pos_backwards = sum(b < a - 0.02 for a, b in zip(pos, pos[1:]))
            pedal_bad = sum(not (0 <= x <= 1.05) for c in ("brakeStatus", "accStatus") for x in values[c])
            speed_negative = sum(x < -0.1 for x in values["speed"])
            speed_kmh = [x * 3.6 for x in values["speed"]]

            result = {
                "recording": row["recording"],
                "lap": target_lap,
                "quality": row["quality"],
                "samples": len(lap_states),
                "duration_s": number(row.get("duration_s")),
                "nominal_dt_ms": nominal_dt_ms,
                "invalid_dt": bad,
                "duplicate_dt": duplicate,
                "backwards_dt": backwards,
                "position_backsteps": pos_backwards,
                "speed_min_kmh": min(speed_kmh) if speed_kmh else None,
                "speed_max_kmh": max(speed_kmh) if speed_kmh else None,
                "pedal_out_of_range": pedal_bad,
                "negative_speed_samples": speed_negative,
            }
            for channel, xs in values.items():
                result[f"{channel}_missing_pct"] = (
                    channel_missing[channel] / channel_total[channel] * 100
                    if channel_total[channel] else 0
                )
                result[f"{channel}_p01"] = quantile(xs, 0.01)
                result[f"{channel}_median"] = quantile(xs, 0.50)
                result[f"{channel}_p99"] = quantile(xs, 0.99)
            lap_results.append(result)

        except Exception as exc:
            lap_load_errors.append(f"{label}: {type(exc).__name__}: {exc}")

    if not lap_results:
        raise SystemExit(
            "No laps could be analysed. Check recording_path resolution and LapCount mapping."
        )

    OUT_LAPS = AUDIT_ROOT / "barcelona_dallara_signal_quality.csv"
    OUT_CHANNELS = AUDIT_ROOT / "barcelona_dallara_channel_summary.csv"

    # Stable, compact per-lap report.
    base_columns = [
        "recording", "lap", "quality", "samples", "duration_s",
        "nominal_dt_ms",
        "backwards_dt", "position_backsteps", "speed_min_kmh",
        "speed_max_kmh", "pedal_out_of_range", "negative_speed_samples",
    ]
    with OUT_LAPS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=base_columns)
        writer.writeheader()
        for result in lap_results:
            writer.writerow({k: result.get(k) for k in base_columns})

    channel_rows = []
    for channel in CHANNELS:
        xs = channel_values[channel]
        total = channel_total[channel]
        channel_rows.append({
            "channel": channel,
            "samples": total,
            "missing_samples": channel_missing[channel],
            "missing_pct": channel_missing[channel] / total * 100 if total else 0,
            "min": min(xs) if xs else None,
            "p01": quantile(xs, 0.01),
            "median": quantile(xs, 0.50),
            "p99": quantile(xs, 0.99),
            "max": max(xs) if xs else None,
        })
    with OUT_CHANNELS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(channel_rows[0]))
        writer.writeheader()
        writer.writerows(channel_rows)

    print("BARCELONA / DALLARA F317 SIGNAL QUALITY")
    print(f"Reference laps selected:       {len(selected)}")
    print(f"Reference laps analysed:       {len(lap_results)}")
    print(f"Pickle/lap mapping errors:      {len(lap_load_errors)}")
    print(f"LapCount mapping warnings:     {len(lapcount_mismatches)}")
    print(f"Total analysed samples:        {sum(r['samples'] for r in lap_results):,}")
    print("Timestamp interval checks:     skipped (currentTime is not cumulative)")
    print("Nominal sample interval:      40.00 ms (25 Hz, upstream conversion setting)")
    print("Measured timestamp jitter:    unavailable from currentTime; not cumulative")

    print("\nCHANNEL SUMMARY")
    print("channel | missing % | min | p01 | median | p99 | max")
    for r in channel_rows:
        print(
            f"{r['channel']} | {r['missing_pct']:.3f} | "
            f"{fmt(r['min'])} | {fmt(r['p01'])} | {fmt(r['median'])} | "
            f"{fmt(r['p99'])} | {fmt(r['max'])}"
        )

    print("\nLAP OUTLIERS")
    flagged = [
        r for r in lap_results
        if r["position_backsteps"] > 0
        or r["pedal_out_of_range"] > 0
        or r["negative_speed_samples"] > 0
    ]
    if not flagged:
        print("No laps flagged by the current basic checks.")
    else:
        for r in flagged[:30]:
            print(
                f"{r['recording']} lap={r['lap']} "
                f"position_backsteps={r['position_backsteps']} "
                f"pedal_out_of_range={r['pedal_out_of_range']} "
                f"negative_speed={r['negative_speed_samples']}"
            )
        if len(flagged) > 30:
            print(f"... {len(flagged) - 30} more flagged laps; see CSV.")

    if lap_load_errors:
        print("\nLOAD ERRORS")
        for error in lap_load_errors[:20]:
            print(error)
    if lapcount_mismatches:
        print("\nLAPCOUNT MISMATCHES")
        for warning in lapcount_mismatches[:20]:
            print(warning)

    print("\nOUTPUTS")
    print(OUT_LAPS.relative_to(ROOT))
    print(OUT_CHANNELS.relative_to(ROOT))
    print(
        "\nImportant: this is a signal-integrity screen, not a physical-unit "
        "validation. Raw channel ranges do not prove units or sign conventions."
    )

if __name__ == "__main__":
    main()
