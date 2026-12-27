
"""Validate live Assetto Corsa shared-memory telemetry."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

from src.telemetry import SharedMemoryTelemetrySource


async def run(hz: int, duration: float) -> int:
    source = SharedMemoryTelemetrySource()

    print("Connecting to Assetto Corsa shared memory...")
    try:
        static_info = source.connect()
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to connect: {exc}")
        return 1

    print(f"Track: {static_info.track}")
    print(f"Car:   {static_info.car_model}")
    print(f"Max RPM: {static_info.max_rpm}")
    print(f"Target polling rate: {hz} Hz")
    print(f"Duration: {duration:.1f} seconds")
    print("\nStarting capture. Press Ctrl+C to stop early.\n")

    frames = 0
    started = time.perf_counter()
    deadline = started + duration
    last_report = started
    interrupted = False

    try:
        async for frame in source.stream(hz, on_error="skip"):
            now = time.perf_counter()
            frames += 1

            physics = frame.physics
            graphics = frame.graphics

            if now - last_report >= 1.0:
                print(
                    f"speed={physics.speed_kmh:6.1f} km/h | "
                    f"rpm={physics.rpm:5d} | "
                    f"gear={physics.gear_label:>2} | "
                    f"gas={physics.gas:.2f} | "
                    f"brake={physics.brake:.2f} | "
                    f"steer={physics.steer_angle:+.3f} | "
                    f"pos={graphics.normalized_car_position:.4f} | "
                    f"lap={graphics.completed_laps}"
                )
                last_report = now

            if now >= deadline:
                break

    except KeyboardInterrupt:
        interrupted = True
    finally:
        elapsed = time.perf_counter() - started
        source.close()

    total_reads = source.total_reads
    unique = source.unique_packets
    duplicates = source.duplicate_packets
    duplicate_pct = (
        100.0 * duplicates / total_reads if total_reads else 0.0
    )
    poll_rate = frames / elapsed if elapsed > 0 else 0.0

    print("\n=== Capture summary ===")
    print(f"Elapsed time:             {elapsed:.2f} s")
    print(f"Frames yielded:           {frames}")
    print(f"Successful poll rate:     {poll_rate:.2f} Hz")
    print(f"Total reads:              {total_reads}")
    print(f"Unique physics packets:   {unique}")
    print(f"Duplicate reads:          {duplicates} ({duplicate_pct:.1f}%)")
    print(f"Physics packet rate:      {source.observed_hz:.2f} Hz")
    print(f"Stopped by Ctrl+C:        {interrupted}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate live Assetto Corsa telemetry."
    )
    parser.add_argument("--hz", type=int, default=60)
    parser.add_argument("--duration", type=float, default=30.0)
    args = parser.parse_args()

    if args.hz <= 0 or args.duration <= 0:
        parser.error("--hz and --duration must be positive")

    try:
        return asyncio.run(run(args.hz, args.duration))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
