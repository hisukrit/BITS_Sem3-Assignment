"""Append-only pipeline run log for local / Streamlit dashboard."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import LOGS_DIR

RUN_LOG_FILE = LOGS_DIR / "run_history.jsonl"


def append_run_log(entry: dict[str, Any]) -> None:
    entry = {**entry, "logged_at_utc": datetime.now(timezone.utc).isoformat()}
    with open(RUN_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def read_run_logs(limit: int = 50) -> list[dict]:
    if not RUN_LOG_FILE.exists():
        return []
    lines = RUN_LOG_FILE.read_text(encoding="utf-8").strip().splitlines()
    entries = [json.loads(line) for line in lines if line.strip()]
    return entries[-limit:]