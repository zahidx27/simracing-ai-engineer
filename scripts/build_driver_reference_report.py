from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "assetto_corsa_gym" / "lap_audit.csv"
OUT = ROOT / "data" / "processed" / "assetto_corsa_gym"


def extract_driver(recording: str) -> str:
    # Dataset filenames follow: track_&_car_&_driver_&_stint_N.pkl
    match = re.search(r"&_([^&]+?)_&_stint_", str(recording), flags=re.IGNORECASE)
    return match.group(1).strip() if match else "unknown"


def main() -> None:
    if not INPUT.exists():
        raise SystemExit(f"Missing audit file: {INPUT}")

    df = pd.read_csv(INPUT)
    required = {
        "recording", "track_layout", "car", "stint", "lap",
        "duration_s", "quality", "complete", "timing_valid",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"lap_audit.csv missing required columns: {missing}")

    df["driver"] = df["recording"].map(extract_driver)
    df["duration_s"] = pd.to_numeric(df["duration_s"], errors="coerce")
    df["complete"] = df["complete"].astype(str).str.lower().eq("true")
    df["timing_valid"] = df["timing_valid"].astype(str).str.lower().eq("true")

    # Only complete, timing-valid laps enter performance summaries.
    valid = df[df["complete"] & df["timing_valid"] & df["duration_s"].gt(0)].copy()
    valid["usable"] = valid["quality"].isin(["strict_clean", "near_clean"])
    clean = valid[valid["usable"]].copy()

    keys = ["track_layout", "car", "driver"]

    if clean.empty:
        raise SystemExit("No complete, timing-valid strict_clean or near_clean laps found.")

    summary = (
        clean.groupby(keys, dropna=False)
        .agg(
            usable_laps=("duration_s", "size"),
            strict_clean_laps=("quality", lambda s: int((s == "strict_clean").sum())),
            near_clean_laps=("quality", lambda s: int((s == "near_clean").sum())),
            stints=("stint", "nunique"),
            best_lap_s=("duration_s", "min"),
            median_lap_s=("duration_s", "median"),
            mean_lap_s=("duration_s", "mean"),
            lap_time_std_s=("duration_s", "std"),
        )
        .reset_index()
    )
    summary["lap_time_cv_pct"] = (
        summary["lap_time_std_s"] / summary["mean_lap_s"] * 100
    )
    summary["consistency_sample"] = summary["usable_laps"].ge(3)
    summary = summary.sort_values(
        ["track_layout", "car", "best_lap_s", "usable_laps"],
        ascending=[True, True, True, False],
    )

    track_car = (
        valid.groupby(["track_layout", "car"], dropna=False)
        .agg(
            audited_complete_laps=("duration_s", "size"),
            strict_clean_laps=("quality", lambda s: int((s == "strict_clean").sum())),
            near_clean_laps=("quality", lambda s: int((s == "near_clean").sum())),
            imperfect_laps=("quality", lambda s: int((s == "imperfect").sum())),
            drivers=("driver", "nunique"),
            stints=("stint", "nunique"),
        )
        .reset_index()
        .sort_values(["track_layout", "car"])
    )

    # Preserve every usable lap for traceability and later telemetry extraction.
    lap_detail = clean[
        ["track_layout", "car", "driver", "stint", "lap", "recording",
         "duration_s", "quality", "samples", "coverage",
         "avg_speed_kmh", "max_speed_kmh"]
    ].sort_values(["track_layout", "car", "driver", "duration_s"])

    OUT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT / "driver_reference_summary.csv"
    track_car_path = OUT / "track_car_reference_summary.csv"
    detail_path = OUT / "usable_reference_laps.csv"

    summary.to_csv(summary_path, index=False)
    track_car.to_csv(track_car_path, index=False)
    lap_detail.to_csv(detail_path, index=False)

    print(f"Audit rows:                  {len(df)}")
    print(f"Complete, timing-valid laps: {len(valid)}")
    print(f"Usable strict/near-clean:    {len(clean)}")
    print(f"Drivers identified:          {clean['driver'].nunique()}")
    print(f"Track/car combinations:      {clean.groupby(['track_layout', 'car']).ngroups}")
    print("\nTRACK / CAR REFERENCE COVERAGE")
    print(track_car.to_string(index=False))
    print("\nDRIVER REFERENCE SUMMARY (top 30 by best lap within track/car)")
    print(summary.head(30).to_string(index=False))
    print("\nOutputs:")
    print(f"  {summary_path.relative_to(ROOT)}")
    print(f"  {track_car_path.relative_to(ROOT)}")
    print(f"  {detail_path.relative_to(ROOT)}")
    print("\nConsistency CV is only meaningful for groups with at least 3 usable laps.")


if __name__ == "__main__":
    main()
