"""The EEG bench recording format. One folder per session:

    eeg.csv      t,chunk,lost_before,TP9,AF7,AF8,TP10
                 one row per sample (256 Hz), microvolts as muselsl delivers them;
                 `chunk` numbers the 12-sample chunks; `lost_before` (on a chunk's
                 first row) counts whole chunks lost just before it
    imu.csv      t,kind,x,y,z      ("acc" g | "gyro" deg/s), to see head movement
    ppg.csv      t,ambient,infrared,red   the forehead PPG (64 Hz) when the headset
                 preset has it on (heart_rate.enabled); recorded since 0.17.1
    events.csv   t,kind,name,text  kind "phase" or "prompt" (protocol.py), or
                 "status" (stream_lost / stream_back)
    meta.json    participant code, headset, config, clocks, counts

Times are on the engine's clock (time.monotonic), the arrival times the
engine itself would use, so replaying a session through `neurocinema.eeg`
gives what the engine would have computed.

This is raw EEG: staff-only bench sessions with consent, under a participant
code, never during visits. `recordings/` is ignored by git.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from neurocinema.ble import EEG_CHANNELS, EEG_CHUNK, EEG_RATE_HZ

EEG_FIELDS = ("t", "chunk", "lost_before", *EEG_CHANNELS)
IMU_FIELDS = ("t", "kind", "x", "y", "z")
EVENT_FIELDS = ("t", "kind", "name", "text")
PPG_FIELDS = ("t", "ambient", "infrared", "red")


class _Csv:
    def __init__(self, path: Path, fields: tuple[str, ...]):
        self._f = open(path, "w", newline="")  # noqa: SIM115 - closed by close()
        self._w = csv.writer(self._f)
        self._w.writerow(fields)
        self.rows = 0

    def row(self, values) -> None:
        self._w.writerow(values)
        self.rows += 1

    def flush(self) -> None:
        self._f.flush()

    def close(self) -> None:
        self._f.close()


class EegWriter(_Csv):
    def __init__(self, path: Path):
        super().__init__(path, EEG_FIELDS)
        self.chunks = 0
        self.lost = 0

    def chunk(self, t_last: float, data: np.ndarray, lost_before: int) -> None:
        n = data.shape[1]
        for i in range(n):
            t = t_last - (n - 1 - i) / EEG_RATE_HZ
            self.row((repr(float(t)), self.chunks, lost_before if i == 0 else 0,
                      *(repr(float(v)) for v in data[:, i])))
        self.chunks += 1
        self.lost += lost_before


class ImuWriter(_Csv):
    def __init__(self, path: Path):
        super().__init__(path, IMU_FIELDS)

    def sample(self, s) -> None:
        self.row((repr(float(s.t)), s.kind, repr(float(s.x)), repr(float(s.y)), repr(float(s.z))))


class PpgWriter(_Csv):
    def __init__(self, path: Path):
        super().__init__(path, PPG_FIELDS)

    def reading(self, r) -> None:
        self.row((repr(float(r.t)), repr(float(r.ambient)), repr(float(r.infrared)), repr(float(r.red))))


class EventWriter(_Csv):
    def __init__(self, path: Path):
        super().__init__(path, EVENT_FIELDS)

    def event(self, t: float, kind: str, name: str, text: str = "") -> None:
        self.row((repr(t), kind, name, text))
        self.flush()


def write_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


# --- reading ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    t: float  # arrival of the last sample, as the engine sees it
    data: np.ndarray  # (4, n) microvolts
    lost_before: int


@dataclass(frozen=True)
class Event:
    t: float
    kind: str
    name: str
    text: str = ""


@dataclass
class Session:
    folder: Path
    chunks: list[Chunk]
    events: list[Event]
    gyro: np.ndarray  # (n, 4): t, x, y, z
    meta: dict
    imu: list = field(default_factory=list)  # ImuSample, acc and gyro, in time order
    ppg: np.ndarray | None = None  # (n, 4): t, ambient, infrared, red; None = not recorded

    def phases(self) -> list[tuple[str, float, float]]:
        """(name, start, end) of each protocol phase, in order."""
        marks = [e for e in self.events if e.kind == "phase"]
        end = self.chunks[-1].t if self.chunks else 0.0
        out = []
        for a, b in zip(marks, [*marks[1:], None]):
            if a.name == "end":
                continue
            out.append((a.name, a.t, b.t if b is not None else end))
        return out


def read_eeg(path: Path) -> list[Chunk]:
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = tuple(next(r))
        if header != EEG_FIELDS:
            raise ValueError(f"{path}: expected columns {EEG_FIELDS}, got {header}")
        rows = [(float(t), int(c), int(lost), *map(float, vals)) for t, c, lost, *vals in r]
    chunks: list[Chunk] = []
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1][1] == rows[i][1]:
            j += 1
        block = rows[i:j + 1]
        data = np.array([r[3:] for r in block], dtype=float).T
        chunks.append(Chunk(block[-1][0], data, block[0][2]))
        i = j + 1
    return chunks


def read_events(path: Path) -> list[Event]:
    with open(path, newline="") as f:
        return [Event(float(r["t"]), r["kind"], r["name"], r["text"]) for r in csv.DictReader(f)]


def read_gyro(path: Path) -> np.ndarray:
    with open(path, newline="") as f:
        rows = [(float(r["t"]), float(r["x"]), float(r["y"]), float(r["z"]))
                for r in csv.DictReader(f) if r["kind"] == "gyro"]
    return np.array(rows, dtype=float).reshape(-1, 4)


def read_imu(path: Path) -> list:
    from neurocinema.samples import ImuSample

    with open(path, newline="") as f:
        return [ImuSample(float(r["t"]), r["kind"], float(r["x"]), float(r["y"]), float(r["z"]))
                for r in csv.DictReader(f)]


def read_ppg(path: Path) -> np.ndarray:
    with open(path, newline="") as f:
        rows = [tuple(float(r[k]) for k in PPG_FIELDS) for r in csv.DictReader(f)]
    return np.array(rows, dtype=float).reshape(-1, 4)


def load_session(folder: Path) -> Session:
    folder = Path(folder)
    if folder.is_file():
        folder = folder.parent
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    imu = folder / "imu.csv"
    ppg = folder / "ppg.csv"
    return Session(folder, read_eeg(folder / "eeg.csv"), read_events(folder / "events.csv"),
                   read_gyro(imu) if imu.exists() else np.zeros((0, 4)), meta,
                   imu=read_imu(imu) if imu.exists() else [],
                   ppg=read_ppg(ppg) if ppg.exists() else None)


__all__ = ["EEG_CHUNK", "Chunk", "EegWriter", "Event", "EventWriter", "ImuWriter", "PpgWriter", "Session",
           "load_session", "write_meta"]
