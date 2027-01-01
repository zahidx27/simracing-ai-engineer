import pickle
from pathlib import Path

ROOT = Path("data/reference/assettoCorsaGym/data_sets")

CASES = [
    {
        "name": "Seat / Adrianremonda",
        "stint": "20240304_AB",
        "recording": "ks_barcelona_&_dallara_f317_&_adrianremonda_&_stint_1.pkl",
        "lap": 0,
        "lo": 0.425,
        "hi": 0.455,
    },
    {
        "name": "Europcar late / Adrianremonda",
        "stint": "20240425_RRK",
        "recording": "ks_barcelona_&_dallara_f317_&_adrianremonda_&_stint_5.pkl",
        "lap": 0,
        "lo": 0.878,
        "hi": 0.902,
    },
    {
        "name": "Seat / KC Sim Racer",
        "stint": "20240410_A_21_231",
        "recording": "ks_barcelona_&_dallara_f317_&_KC Sim Racer_&_stint_4.pkl",
        "lap": 5,
        "lo": 0.432,
        "hi": 0.462,
    },
]

for c in CASES:
    path = ROOT / "ks_barcelona-layout_gp" / "dallara_f317" / c["stint"] / "laps" / c["recording"]
    print(f"\n{'='*24}\n{c['name']}\n{path}")

    with path.open("rb") as f:
        states = pickle.load(f)["states"]

    matching = [
        (i, s) for i, s in enumerate(states)
        if int(s.get("LapCount", -1)) == c["lap"]
        and c["lo"] <= float(s.get("NormalizedSplinePosition", -1)) <= c["hi"]
    ]

    print(f"Matching samples: {len(matching)}")
    for i, s in matching:
        pos = float(s["NormalizedSplinePosition"])
        speed = float(s["speed"]) * 3.6
        brake = float(s.get("brakeStatus", 0)) * 100
        throttle = float(s.get("accStatus", 0)) * 100
        steer = float(s.get("steerAngle", 0))
        print(
            f"{i:5d} pos={pos:.5f} speed={speed:7.2f} "
            f"brake={brake:6.1f}% throttle={throttle:6.1f}% "
            f"steer={steer:8.2f}"
        )
