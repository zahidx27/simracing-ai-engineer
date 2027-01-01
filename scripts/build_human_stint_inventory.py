from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = REPO_ROOT / "data" / "reference" / "assettoCorsaGym"
MANIFEST = DATASET_ROOT / "paths.yml"
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "assetto_corsa_gym"


def main() -> None:
    if not MANIFEST.exists():
        raise SystemExit(f"Manifest not found: {MANIFEST}")

    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8")) or {}
    rows: list[dict[str, object]] = []

    for track, cars in manifest.items():
        if not isinstance(cars, dict):
            continue
        for car, entries in cars.items():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict) or entry.get("type") != "human":
                    continue

                stint_id = str(entry.get("id", "")).strip()
                if not stint_id:
                    continue

                stint_dir = DATASET_ROOT / "data_sets" / track / car / stint_id
                lap_dir = stint_dir / "laps"
                pkl_files = sorted(lap_dir.glob("*.pkl")) if lap_dir.exists() else []
                ld_files = sorted(stint_dir.rglob("*.ld")) if stint_dir.exists() else []

                rows.append({
                    "track": track,
                    "car": car,
                    "stint_id": stint_id,
                    "source_format": entry.get("data_type", ""),
                    "auto_shift": entry.get("auto_shift", ""),
                    "force_feedback": entry.get("ff", ""),
                    "local_directory_exists": stint_dir.exists(),
                    "local_pkl_count": len(pkl_files),
                    "local_ld_count": len(ld_files),
                    "status": (
                        "downloaded"
                        if pkl_files
                        else "directory_without_pkl"
                        if stint_dir.exists()
                        else "missing"
                    ),
                    "expected_pattern": f"data_sets/{track}/{car}/{stint_id}/laps/*.pkl",
                })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "human_stint_inventory.csv"
    json_path = OUTPUT_DIR / "human_stint_inventory.json"
    download_path = OUTPUT_DIR / "human_stint_download_plan.txt"

    fieldnames = list(rows[0]) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)

    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    missing = [r for r in rows if r["status"] == "missing"]
    patterns = [
        str(r["expected_pattern"])
        for r in missing
    ]
    download_path.write_text("\n".join(patterns) + ("\n" if patterns else ""), encoding="utf-8")

    by_track: dict[str, int] = {}
    by_car: dict[str, int] = {}
    for row in rows:
        by_track[str(row["track"])] = by_track.get(str(row["track"]), 0) + 1
        by_car[str(row["car"])] = by_car.get(str(row["car"]), 0) + 1

    print(f"Human stints in manifest: {len(rows)}")
    print(f"Already downloaded:       {sum(r['status'] == 'downloaded' for r in rows)}")
    print(f"Missing locally:          {len(missing)}")
    print(f"Directories without PKL:  {sum(r['status'] == 'directory_without_pkl' for r in rows)}")
    print("\nStints by track:")
    for key, value in sorted(by_track.items()):
        print(f"  {key}: {value}")
    print("\nStints by car:")
    for key, value in sorted(by_car.items()):
        print(f"  {key}: {value}")
    print("\nOutputs:")
    print(f"  {csv_path.relative_to(REPO_ROOT)}")
    print(f"  {json_path.relative_to(REPO_ROOT)}")
    print(f"  {download_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
