"""Each headset's gyro noise on its stand, kept in a small file across engine starts.

The engine learns a headset's stand noise only while it lies idle on the stand.
A headset handled at startup calibrates and goes active without ever being
idle, so without this file the put-down rule would stay off for that whole run.

Keyed by the headset's Bluetooth name (the noise belongs to the sensor, a
registry label can move to another headset). File format:

    {"Muse-1E58": {"dps": 0.31, "at": "2026-11-30T14:02:11", "learned_s": 85}}
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


class StandNoiseStore:
    def __init__(self, path: Path | None, max_dps: float):
        """`path` None = keep nothing. Values at or above `max_dps` (the
        put-down cap) are ignored on load: they could never come from a stand."""
        self.path = path
        self.max_dps = max_dps
        self._values: dict[str, dict] = self._load()

    def get(self, key: str | None) -> float | None:
        entry = self._values.get(key) if key is not None else None
        return None if entry is None else entry["dps"]

    def put(self, key: str | None, dps: float, learned_s: float) -> None:
        if key is None or self.path is None:
            return
        self._values[key] = {
            "dps": round(float(dps), 4),
            "at": datetime.now().isoformat(timespec="seconds"),
            "learned_s": round(learned_s),
        }
        self._write()

    def _load(self) -> dict[str, dict]:
        if self.path is None or not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text())
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
        except (OSError, ValueError) as e:
            log.warning("stand noise file %s unreadable, ignored: %s", self.path, e)
            return {}
        values = {}
        for key, entry in data.items():
            dps = entry.get("dps") if isinstance(entry, dict) else None
            if isinstance(dps, (int, float)) and 0 < dps < self.max_dps:
                values[key] = dict(entry, dps=float(dps))
            else:
                log.warning("stand noise for %s ignored: %r", key, entry)
        if values:
            log.info("stand noise loaded: %s",
                     ", ".join(f"{k} {v['dps']:.3f} deg/s" for k, v in values.items()))
        return values

    def _write(self) -> None:
        assert self.path is not None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self._values, indent=2, sort_keys=True) + "\n")
            os.replace(tmp, self.path)  # atomic: a crash never leaves half a file
        except OSError as e:
            log.warning("could not save stand noise to %s: %s", self.path, e)
