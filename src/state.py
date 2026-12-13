"""state.json persistence."""
import json
from datetime import datetime, timezone

import config

DEFAULT = {"status": "FLAT", "symbol": None, "entry_price": None, "quantity": None,
           "entry_time": None, "last_alert_hash": None}


def load(path=None) -> dict:
    path = path or config.STATE_FILE
    if not path.exists():
        return dict(DEFAULT)
    state = json.loads(path.read_text())  # a corrupt file must fail loudly, never reset to FLAT
    if state.get("status") not in ("FLAT", "IN_POSITION"):
        raise ValueError(f"invalid status in {path.name}: {state.get('status')!r}")
    return {**DEFAULT, **state}


def save(state: dict, path=None) -> None:
    path = path or config.STATE_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(path)


def iso(now: float) -> str:
    return datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds")


def ts(value: str | None) -> float:
    return datetime.fromisoformat(value).timestamp() if value else 0.0
