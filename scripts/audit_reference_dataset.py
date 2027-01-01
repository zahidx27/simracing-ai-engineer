from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def number(sample: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(sample.get(key, default))
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def truth_count(samples: list[dict[str, Any]], key: str) -> int:
    return sum(bool(sample.get(key, False)) for sample in samples)


def lap_coverage(samples: list[dict[str, Any]]) -> float:
    """Forward progress through normalized spline position, accounting for wrap."""
    if len(samples) < 2:
        return 0.0
    positions = [number(s, "NormalizedSplinePosition") % 1.0 for s in samples]
    progress = positions[-1] - positions[0]
    for before, after in zip(positions, positions[1:]):
        if after - before < -0.5:
            progress += 1.0
    return max(0.0, min(progress, 1.0))


def audit_lap(
    recording: Path,
    dataset_root: Path,
    lap_number: int,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    positions = [number(s, "NormalizedSplinePosition") for s in samples]
    speeds = [number(s, "speed") * 3.6 for s in samples]  # source speed is m/s
    lap_times = [number(s, "lap time") for s in samples]
    # currentTime is lap time / 1000 in the inspected dataset.
    timestamps = [number(s, "currentTime") * 1000.0 for s in samples]
    intervals = [b - a for a, b in zip(timestamps, timestamps[1:])]
    positive_intervals = [dt for dt in intervals if dt > 0]
    invalid_intervals = sum(dt <= 0 for dt in intervals)

    invalidated = truth_count(samples, "lap invalidated")
    pit_samples = truth_count(samples, "in pit")
    backwards_samples = truth_count(samples, "going_backwards")
    off_track = truth_count(samples, "out_of_track")
    tyres_out_samples = sum(number(s, "numberOfTyresOut") > 0 for s in samples)
    tyres_out_total = sum(max(0.0, number(s, "numberOfTyresOut")) for s in samples)
    coverage = lap_coverage(samples)
    duration = lap_times[-1] if lap_times else 0.0

    complete = coverage >= 0.98 and len(samples) >= 1000
    timing_valid = bool(positive_intervals) and invalid_intervals == 0
    if not complete:
        quality = "partial"
    elif invalidated or pit_samples or backwards_samples or off_track:
        quality = "imperfect"
    elif tyres_out_samples == 0:
        quality = "strict_clean"
    elif tyres_out_samples <= 5 and tyres_out_total <= 5:
        quality = "near_clean"
    else:
        quality = "imperfect"

    relative_path = recording.relative_to(dataset_root).as_posix()
    parts = recording.relative_to(dataset_root).parts
    # Expected layout: data_sets/<track-layout>/<car>/<stint>/laps/<file>.pkl
    track_layout = parts[1] if len(parts) > 1 else ""
    car = parts[2] if len(parts) > 2 else ""
    stint = parts[3] if len(parts) > 3 else ""

    return {
        "recording": recording.name,
        "recording_path": relative_path,
        "track_layout": track_layout,
        "car": car,
        "stint": stint,
        "lap": lap_number,
        "samples": len(samples),
        "duration_s": round(duration, 3),
        "coverage": round(coverage, 5),
        "complete": complete,
        "timing_valid": timing_valid,
        "median_sample_interval_ms": round(statistics.median(positive_intervals) * 1000, 3)
        if positive_intervals else 0.0,
        "invalid_intervals": invalid_intervals,
        "invalidated_samples": invalidated,
        "pit_samples": pit_samples,
        "backwards_samples": backwards_samples,
        "off_track_samples": off_track,
        "tyres_out_samples": tyres_out_samples,
        "tyres_out_total": int(tyres_out_total),
        "avg_speed_kmh": round(statistics.fmean(speeds), 2) if speeds else 0.0,
        "max_speed_kmh": round(max(speeds), 2) if speeds else 0.0,
        "min_speed_kmh": round(min(speeds), 2) if speeds else 0.0,
        "position_start": round(positions[0], 5) if positions else 0.0,
        "position_end": round(positions[-1], 5) if positions else 0.0,
        "quality": quality,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit AssettoCorsaGym pickle telemetry.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/reference/assettoCorsaGym"),
        help="AssettoCorsaGym dataset root",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/assetto_corsa_gym"),
        help="Directory for audit outputs",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"Dataset root does not exist: {root}")

    recordings = sorted(root.rglob("*.pkl"))
    if not recordings:
        parser.error(f"No .pkl recordings found under: {root}")

    rows: list[dict[str, Any]] = []
    recording_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for recording in recordings:
        try:
            # Dataset files are trusted inputs downloaded from the named HF dataset.
            with recording.open("rb") as handle:
                payload = pickle.load(handle)
            states = payload.get("states", [])
            if not isinstance(states, list) or not states:
                raise ValueError("missing or empty states list")

            laps: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for sample in states:
                if not isinstance(sample, dict):
                    continue
                laps[int(number(sample, "LapCount"))].append(sample)

            file_rows = [
                audit_lap(recording, root, lap_number, samples)
                for lap_number, samples in sorted(laps.items())
            ]
            rows.extend(file_rows)
            recording_rows.append(
                {
                    "recording": recording.name,
                    "recording_path": recording.relative_to(root).as_posix(),
                    "samples": len(states),
                    "lap_count": len(file_rows),
                    "usable_complete_laps": sum(bool(r["complete"]) for r in file_rows),
                    "strict_clean_laps": sum(r["quality"] == "strict_clean" for r in file_rows),
                    "near_clean_laps": sum(r["quality"] == "near_clean" for r in file_rows),
                    "imperfect_laps": sum(r["quality"] == "imperfect" for r in file_rows),
                    "partial_laps": sum(r["quality"] == "partial" for r in file_rows),
                }
            )
        except Exception as exc:  # keep auditing the remaining recordings
            errors.append(
                {
                    "recording_path": recording.relative_to(root).as_posix(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    args.output.mkdir(parents=True, exist_ok=True)
    lap_csv = args.output / "lap_audit.csv"
    recording_csv = args.output / "recording_audit.csv"
    summary_json = args.output / "dataset_summary.json"

    if rows:
        with lap_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    if recording_rows:
        with recording_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(recording_rows[0]))
            writer.writeheader()
            writer.writerows(recording_rows)

    quality_counts: dict[str, int] = defaultdict(int)
    track_counts: dict[str, int] = defaultdict(int)
    car_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        quality_counts[str(row["quality"])] += 1
        track_counts[str(row["track_layout"])] += 1
        car_counts[str(row["car"])] += 1

    summary = {
        "dataset_root": str(root),
        "recordings_found": len(recordings),
        "recordings_audited": len(recording_rows),
        "recording_errors": errors,
        "laps_audited": len(rows),
        "quality_counts": dict(sorted(quality_counts.items())),
        "tracks": dict(sorted(track_counts.items())),
        "cars": dict(sorted(car_counts.items())),
        "outputs": {
            "lap_audit": str(lap_csv),
            "recording_audit": str(recording_csv),
            "summary": str(summary_json),
        },
        "notes": [
            "currentTime is interpreted as lap time in seconds divided by 1000, based on manual validation.",
            "speed is converted from m/s to km/h, based on manual inspection.",
            "strict_clean requires a complete lap with no invalidation, pit, reverse, off-track, or tyre-out samples.",
            "near_clean allows at most five samples with nonzero numberOfTyresOut and no other quality flags.",
            "quality labels are first-pass filters and should be reviewed before model training.",
            "pickle loading executes Python deserialization; only audit trusted dataset files.",
        ],
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Recordings found:   {len(recordings)}")
    print(f"Recordings audited: {len(recording_rows)}")
    print(f"Recording errors:   {len(errors)}")
    print(f"Laps audited:       {len(rows)}")
    print(f"Quality counts:     {dict(sorted(quality_counts.items()))}")
    print(f"Tracks:             {dict(sorted(track_counts.items()))}")
    print(f"Cars:               {dict(sorted(car_counts.items()))}")
    print(f"\nOutputs:\n  {lap_csv}\n  {recording_csv}\n  {summary_json}")
    if errors:
        print("\nErrors:")
        for error in errors:
            print(f"  {error['recording_path']}: {error['error']}")
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
