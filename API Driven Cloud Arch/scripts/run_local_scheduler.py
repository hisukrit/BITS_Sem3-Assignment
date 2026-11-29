#!/usr/bin/env python3
"""
Local fallback scheduler (every 2 minutes) when Prefect worker is not running.
For production / assignment demo, prefer Prefect Server + deployment.
"""
import time

from src.pipeline.flow import credit_default_pipeline

INTERVAL_SECONDS = 120


def main() -> None:
    print(f"Running pipeline every {INTERVAL_SECONDS}s. Ctrl+C to stop.")
    while True:
        credit_default_pipeline()
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()