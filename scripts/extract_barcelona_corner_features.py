from __future__ import annotations

import configparser
import csv
import math
import pickle
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "reference" / "assettoCorsaGym"
AUDIT_ROOT = ROOT / "data" / "processed" / "assetto_corsa_gym"
LAP_AUDIT = AUDIT_ROOT / "usable_reference_laps.csv"
SECTIONS_FILE = ROOT / "data" / "sections_barcelona.ini"

TARGET_TRACK = "ks_barcelona-layout_gp"
TARGET_CAR = "dallara_f317"
SAMPLE_HZ = 25.0
BRAKE_ON = 0.10
THROTTLE_ON = 0.10
STEER_DERIVATIVE_WINDOW = 3  # samples; descriptive only, not a turn-in classifier

def num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None

def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    ys = sorted(xs)
    p = (len(ys) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return ys[lo] + (ys[hi] - ys[lo]) * (p - lo)

def median_or_none(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None

def parse_sections(path: Path) -> list[dict[str, Any]]:
    parser = configparser.ConfigParser()
    parser.read(path, encoding="utf-8")
    sections = []
    for name in parser.sections():
        item = parser[name]
        try:
            start, end = float(item["IN"]), float(item["OUT"])
        except (KeyError, ValueError):
            continue
        label = item.get("TEXT", name).strip()
        sections.append({"section_id": name, "name": label, "start": start, "end": end})
    if not sections:
        raise SystemExit(f"No valid [SECTION_n] entries found in {path}")
    return sections

def in_range(pos: float, start: float, end: float) -> bool:
    return start <= pos <= end if start <= end else (pos >= start or pos <= end)

def contiguous_runs(indices: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for idx in indices:
        if not runs or idx != runs[-1][-1] + 1:
            runs.append([idx])
        else:
            runs[-1].append(idx)
    return runs

def load_laps() -> list[dict[str, Any]]:
    if not LAP_AUDIT.exists():
        raise SystemExit(f"Missing {LAP_AUDIT}; run build_driver_reference_report.py first.")
    with LAP_AUDIT.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [
        r for r in rows
        if r.get("track_layout") == TARGET_TRACK
        and r.get("car") == TARGET_CAR
        and r.get("quality") in {"strict_clean", "near_clean"}
    ]

def main() -> None:
    if not SECTIONS_FILE.exists():
        raise SystemExit(f"Missing track sections file: {SECTIONS_FILE}")
    sections = parse_sections(SECTIONS_FILE)
    laps = load_laps()
    if not laps:
        raise SystemExit("No strict/near-clean Barcelona Dallara laps found.")

    output: list[dict[str, Any]] = []
    errors: list[str] = []

    for row in laps:
        rel = (
            Path("data_sets") / row["track_layout"] / row["car"]
            / row["stint"] / "laps" / row["recording"]
        )
        pkl_path = DATA_ROOT / rel
        label = f'{row["recording"]} lap={row["lap"]}'
        try:
            with pkl_path.open("rb") as f:
                states = pickle.load(f)["states"]
            lap_no = int(float(row["lap"]))
            samples = [
                s for s in states
                if isinstance(s, dict)
                and num(s.get("LapCount")) is not None
                and int(float(s["LapCount"])) == lap_no
            ]
            if len(samples) < 100:
                errors.append(f"{label}: only {len(samples)} samples")
                continue

            # Use sample index for time: the source conversion downsamples to 25 Hz.
            pos = [num(s.get("NormalizedSplinePosition")) for s in samples]
            speed = [num(s.get("speed")) for s in samples]
            brake = [num(s.get("brakeStatus")) for s in samples]
            throttle = [num(s.get("accStatus")) for s in samples]
            steer = [num(s.get("steerAngle")) for s in samples]
            n = len(samples)

            for sec in sections:
                selected = [
                    i for i, p in enumerate(pos)
                    if p is not None and in_range(p, sec["start"], sec["end"])
                ]
                runs = contiguous_runs(selected)
                # A section should normally be one contiguous interval in a lap.
                # If the normalized spline wraps, merge first/last runs only for
                # sections explicitly crossing 1.0 -> 0.0.
                if not selected:
                    continue
                # Choose the longest run to avoid a single noisy spline backstep
                # creating duplicated section samples.
                indices = max(runs, key=len)
                if len(indices) < 5:
                    continue

                sec_speed = [speed[i] for i in indices if speed[i] is not None]
                sec_brake = [brake[i] for i in indices if brake[i] is not None]
                sec_throttle = [throttle[i] for i in indices if throttle[i] is not None]
                sec_steer = [steer[i] for i in indices if steer[i] is not None]
                if not sec_speed:
                    continue

                # Braking event: first threshold crossing within the section,
                # peak pressure, and duration above threshold. These are
                # descriptive observations, not optimal braking targets.
                brake_indices = [i for i in indices if brake[i] is not None and brake[i] >= BRAKE_ON]
                brake_start = brake_indices[0] if brake_indices else None
                peak_brake_idx = max(indices, key=lambda i: brake[i] if brake[i] is not None else -1)
                min_speed_idx = min(indices, key=lambda i: speed[i] if speed[i] is not None else float("inf"))
                throttle_indices = [
                    i for i in indices
                    if i >= min_speed_idx
                    and throttle[i] is not None and throttle[i] >= THROTTLE_ON
                ]
                throttle_start = throttle_indices[0] if throttle_indices else None

                # Steering-change proxy: max absolute first difference within section.
                steer_diffs = [
                    abs(steer[i] - steer[i - 1])
                    for i in indices[1:]
                    if steer[i] is not None and steer[i - 1] is not None
                ]

                entry_i, exit_i = indices[0], indices[-1]
                output.append({
                    "recording": row["recording"],
                    "driver": row["driver"],
                    "stint": row["stint"],
                    "lap": lap_no,
                    "quality": row["quality"],
                    "section_id": sec["section_id"],
                    "section": sec["name"],
                    "section_in": sec["start"],
                    "section_out": sec["end"],
                    "samples": len(indices),
                    "entry_speed_kmh": speed[entry_i] * 3.6 if speed[entry_i] is not None else None,
                    "exit_speed_kmh": speed[exit_i] * 3.6 if speed[exit_i] is not None else None,
                    "min_speed_kmh": min(sec_speed) * 3.6,
                    "min_speed_pos": pos[min_speed_idx],
                    "peak_brake_pct": max(sec_brake) * 100 if sec_brake else None,
                    "brake_onset_pos": pos[brake_start] if brake_start is not None else None,
                    "brake_onset_s_from_section_start": (brake_start - entry_i) / SAMPLE_HZ if brake_start is not None else None,
                    "brake_samples": len(brake_indices),
                    "throttle_onset_pos_after_min_speed": pos[throttle_start] if throttle_start is not None else None,
                    "throttle_onset_s_after_min_speed": (throttle_start - min_speed_idx) / SAMPLE_HZ if throttle_start is not None else None,
                    "throttle_at_section_exit_pct": throttle[exit_i] * 100 if throttle[exit_i] is not None else None,
                    "steer_abs_p95_raw": pct([abs(x) for x in sec_steer], 0.95),
                    "max_steer_step_raw": max(steer_diffs) if steer_diffs else None,
                })

        except Exception as exc:
            errors.append(f"{label}: {type(exc).__name__}: {exc}")

    if not output:
        raise SystemExit("No section features extracted; inspect section boundaries and lap positions.")

    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    per_lap_path = AUDIT_ROOT / "barcelona_dallara_corner_features.csv"
    summary_path = AUDIT_ROOT / "barcelona_dallara_corner_summary.csv"
    fields = list(output[0])
    with per_lap_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)

    summary = []
    for sec in sections:
        rows = [r for r in output if r["section_id"] == sec["section_id"]]
        if not rows:
            continue
        for metric in (
            "entry_speed_kmh", "exit_speed_kmh", "min_speed_kmh",
            "peak_brake_pct", "brake_onset_pos",
            "throttle_onset_pos_after_min_speed",
            "throttle_at_section_exit_pct",
        ):
            xs = [num(r[metric]) for r in rows]
            xs = [x for x in xs if x is not None]
            summary.append({
                "section_id": sec["section_id"],
                "section": sec["name"],
                "metric": metric,
                "laps": len(xs),
                "median": median_or_none(xs),
                "p25": pct(xs, 0.25),
                "p75": pct(xs, 0.75),
            })
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    print("BARCELONA / DALLARA CORNER-SECTION FEATURE EXTRACTION")
    print(f"Sections parsed:       {len(sections)}")
    print(f"Reference laps:        {len(laps)}")
    print(f"Lap/recording errors:  {len(errors)}")
    print(f"Section observations:  {len(output)}")
    print("\nSECTION COVERAGE")
    for sec in sections:
        count = sum(r["section_id"] == sec["section_id"] for r in output)
        print(f"{sec['section_id']} | {sec['name']} | {count}/{len(laps)} laps")
    print("\nSUMMARY: median and IQR across available laps")
    for sec in sections:
        rows = [r for r in summary if r["section_id"] == sec["section_id"]]
        if not rows:
            continue
        def get(metric: str) -> str:
            r = next((x for x in rows if x["metric"] == metric), None)
            if not r or r["median"] is None:
                return "-"
            return f"{r['median']:.3f} [{r['p25']:.3f}, {r['p75']:.3f}]"
        print(
            f"{sec['name']}: entry={get('entry_speed_kmh')} km/h; "
            f"min={get('min_speed_kmh')} km/h; exit={get('exit_speed_kmh')} km/h; "
            f"brake={get('peak_brake_pct')}%; brake_pos={get('brake_onset_pos')}; "
            f"throttle_pos={get('throttle_onset_pos_after_min_speed')}"
        )
    if errors:
        print("\nERRORS")
        for e in errors[:20]:
            print(e)
    print("\nOUTPUTS")
    print(per_lap_path.relative_to(ROOT))
    print(summary_path.relative_to(ROOT))
    print("\nCaution: sections.ini regions can include straights or multiple corners.")
    print("These are descriptive section-level metrics, not ideal driving targets.")

if __name__ == "__main__":
    main()
