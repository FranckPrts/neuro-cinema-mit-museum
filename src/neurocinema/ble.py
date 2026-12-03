"""The Bluetooth side of the in-process headset connection.

One background thread (`BleWorker`) owns the Bluetooth link. It only does what
it is told (scan, connect, disconnect) and reports back through queues; every
decision is made by `headsets.HeadsetManager` on the main loop.

The real link goes through muselsl's `Muse` class (bleak underneath), without
`muselsl stream` and without LSL. With PPG on, the headset is put in preset
p50 (the PPG LED lights up) and the three optical channels arrive as their
own stream, next to the IMU and battery. With EEG on, the four electrodes
(TP9, AF7, AF8, TP10) arrive as a third stream of 12-sample chunks at 256 Hz.
`FakeDriver` stands in for it in tests and in `nc-engine --sim-headsets`.

The worker also counts what arrives on each stream (`StreamStats`) and logs
the counts every minute, so the extra Bluetooth load of PPG and EEG can be
measured on hardware. Only counts are logged, never sensor values.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import random
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

IMU_RATE_HZ = 52.0
PPG_RATE_HZ = 64.0
# Muse 2 preset that switches the PPG sensor on (muselsl's default p21 leaves it off).
PPG_PRESET = "p50"
# EEG: muselsl delivers one 12-sample packet per electrode, 256 samples/s each.
# Its fifth row (right AUX) is dropped.
EEG_RATE_HZ = 256.0
EEG_CHUNK = 12
EEG_CHANNELS = ("TP9", "AF7", "AF8", "TP10")
# Chunks the worker holds for the main loop (30 s); beyond that they are
# dropped and the next chunk is marked as following lost ones.
EEG_QUEUE_CHUNKS = int(EEG_RATE_HZ * 30 / EEG_CHUNK)
# Stream counts are logged this often while a headset is connected.
STATS_EVERY_S = 60.0

# Callbacks a driver calls from inside connect()/pump().
OnImu = Callable[[str, float, float, float, float], None]  # kind, t, x, y, z
OnBattery = Callable[[float, float], None]  # percent, t
OnPpg = Callable[[float, float, float, float], None]  # t, ambient, infrared, red
# t (arrival of the last sample), data (4 x 12 microvolts, rows EEG_CHANNELS),
# whole chunks lost just before this one (from the headset's packet counter).
OnEeg = Callable[[float, np.ndarray, int], None]


class ConnectError(RuntimeError):
    pass


@dataclass(frozen=True)
class Seen:
    """A Muse found by a scan."""

    name: str
    address: str


class BleDriver(Protocol):
    def scan(self, timeout_s: float) -> list[Seen]:
        """Muses currently advertising (i.e. switched on and not connected)."""

    def connect(self, address: str, name: str, on_imu: OnImu, on_battery: OnBattery,
                on_ppg: OnPpg | None = None, on_eeg: OnEeg | None = None) -> None:
        """Connect and start streaming ACC + GYRO (+ PPG if on_ppg, + EEG if on_eeg).
        Raises ConnectError."""

    def pump(self, seconds: float) -> None:
        """Let the Bluetooth stack deliver data for this long (callbacks run here)."""

    def disconnect(self) -> None: ...


def zero_rows(data: np.ndarray) -> tuple[bool, ...]:
    """Per electrode: the chunk's row is all exact zeros.

    muselsl zeroes its buffer after each chunk, so an electrode whose packet
    was lost arrives as 12 exact zeros (raw 2048 for 12 samples running never
    happens in a real signal)."""
    return tuple(bool(v) for v in np.all(data == 0.0, axis=1))


# --- worker ---------------------------------------------------------------------


@dataclass(frozen=True)
class ImuReading:
    label: str
    kind: str
    t: float
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class PpgReading:
    """One PPG sample: raw light levels of the three optical channels."""

    label: str
    t: float
    ambient: float
    infrared: float
    red: float


@dataclass(frozen=True)
class EegChunk:
    """12 samples of the four EEG electrodes, 1/256 s apart.

    `t` is the arrival time of the last sample. `zero_rows` flags electrodes
    whose packet was lost (12 zeros, see `zero_rows`). `lost_before` counts
    whole chunks missing just before this one: lost on the Bluetooth link
    (headset packet counter) or dropped because the worker's queue was full.
    """

    label: str
    t: float
    data: np.ndarray  # (4, EEG_CHUNK) microvolts, rows EEG_CHANNELS
    zero_rows: tuple[bool, ...]
    lost_before: int = 0


class StreamStats:
    """What arrived on each stream since the last report. Counts only.

    IMU gaps are gyro samples more than `IMU_GAP_S` after the previous one
    (nominal 1/52 s): Bluetooth packets that never arrived, or a stalled link.
    """

    IMU_GAP_S = 2.5 / IMU_RATE_HZ

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.imu = 0
        self.imu_gaps = 0
        self.imu_max_gap_s = 0.0
        self._last_gyro_t: float | None = None
        self.ppg = 0
        self.eeg_chunks = 0
        self.eeg_lost_chunks = 0
        self.eeg_zero_rows = [0] * len(EEG_CHANNELS)

    def gyro(self, t: float) -> None:
        if self._last_gyro_t is not None:
            gap = t - self._last_gyro_t
            if gap > self.IMU_GAP_S:
                self.imu_gaps += 1
                self.imu_max_gap_s = max(self.imu_max_gap_s, gap)
        self._last_gyro_t = t

    def as_dict(self) -> dict:
        return {
            "imu": self.imu, "imu_gaps": self.imu_gaps, "imu_max_gap_s": round(self.imu_max_gap_s, 3),
            "ppg": self.ppg, "eeg_chunks": self.eeg_chunks, "eeg_lost_chunks": self.eeg_lost_chunks,
            "eeg_zero_rows": dict(zip(EEG_CHANNELS, self.eeg_zero_rows)),
        }


class BleWorker:
    """Runs a driver on its own thread. Thread-safe API for the main loop.

    Events (drained with `events()`), as tuples:
      ("scan", [Seen, ...])
      ("connected", label)
      ("connect_failed", label, message)
      ("disconnected", label)
      ("battery", label, percent, t)
    """

    def __init__(self, driver: BleDriver, start_thread: bool = True, ppg: bool = False, eeg: bool = False,
                 clock: Callable[[], float] = time.monotonic):
        self.driver = driver
        self.ppg = ppg
        self.eeg = eeg
        self.clock = clock  # only paces the stream-count log
        self._ppg: deque[PpgReading] = deque(maxlen=int(PPG_RATE_HZ * 30))
        self._eeg: deque[EegChunk] = deque()
        self._eeg_overflow = 0  # chunks dropped on a full queue, not yet reported
        self.stats = StreamStats()  # touched on the worker thread only
        self._stats_since = 0.0
        self._commands: queue.Queue[tuple] = queue.Queue()
        self._events: queue.Queue[tuple] = queue.Queue()
        self._readings: deque[ImuReading] = deque(maxlen=5000)
        self._label: str | None = None  # connected headset
        self._busy = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start_thread:
            self._thread = threading.Thread(target=self._run, name="ble-worker", daemon=True)
            self._thread.start()

    # --- main-loop API ---------------------------------------------------------------

    def request_scan(self, timeout_s: float) -> None:
        self._busy.set()
        self._commands.put(("scan", timeout_s))

    def request_connect(self, label: str, name: str, address: str | None) -> None:
        self._busy.set()
        self._commands.put(("connect", label, name, address))

    def request_disconnect(self) -> None:
        self._commands.put(("disconnect",))

    @property
    def busy(self) -> bool:
        """A scan or connect is queued or running."""
        return self._busy.is_set()

    def events(self) -> list[tuple]:
        out = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                return out

    def readings(self) -> list[ImuReading]:
        out = []
        while self._readings:
            out.append(self._readings.popleft())
        return out

    def ppg_readings(self) -> list[PpgReading]:
        out = []
        while self._ppg:
            out.append(self._ppg.popleft())
        return out

    def eeg_chunks(self) -> list[EegChunk]:
        out = []
        while self._eeg:
            out.append(self._eeg.popleft())
        return out

    def close(self) -> None:
        self._stop.set()
        self._commands.put(("stop",))
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        else:
            self._drop()

    # --- worker thread -----------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            self.step(wait_s=0.0 if self._label else 0.05)
        self._drop()

    def step(self, wait_s: float = 0.0) -> None:
        """One command, or one pump of the link. Called by the thread (or by tests)."""
        try:
            cmd = self._commands.get(timeout=wait_s) if wait_s > 0 else self._commands.get_nowait()
        except queue.Empty:
            cmd = None
        if cmd is not None:
            try:
                self._handle(cmd)
            except Exception:  # noqa: BLE001 - the worker must never die
                log.exception("Bluetooth command %s failed", cmd[0])
            finally:
                if self._commands.empty():
                    self._busy.clear()
            return
        if self._label is not None:
            try:
                self.driver.pump(0.05)
            except Exception:  # noqa: BLE001
                log.exception("Bluetooth link to headset %s failed", self._label)
                self._drop()
                return
            if self.clock() - self._stats_since >= STATS_EVERY_S:
                self._log_stats()

    def _log_stats(self) -> None:
        now = self.clock()
        s, seconds = self.stats, max(1e-6, now - self._stats_since)
        parts = [f"imu {s.imu / seconds:.1f}/s, {s.imu_gaps} gaps (max {s.imu_max_gap_s:.2f} s)"]
        if self.ppg:
            parts.append(f"ppg {s.ppg / seconds:.1f}/s")
        if self.eeg:
            zeros = " ".join(f"{c}:{n}" for c, n in zip(EEG_CHANNELS, s.eeg_zero_rows))
            parts.append(f"eeg {s.eeg_chunks / seconds:.1f} chunks/s, {s.eeg_lost_chunks} lost, "
                         f"zero rows {zeros}")
        log.info("headset %s streams over %.0f s: %s", self._label or "-", seconds, "; ".join(parts))
        s.reset()
        self._stats_since = now

    def _handle(self, cmd: tuple) -> None:
        kind = cmd[0]
        if kind == "stop":
            return
        if kind == "scan":
            if self._label is not None:
                return  # never scan while streaming
            self._events.put(("scan", self.driver.scan(cmd[1])))
        elif kind == "connect":
            _, label, name, address = cmd
            self._drop()
            if not address:
                found = [s for s in self.driver.scan(5.0) if s.name == name]
                if not found:
                    self._events.put(("connect_failed", label, f"{name} not found; is it switched on?"))
                    return
                address = found[0].address
            extra = {"on_eeg": self._eeg_cb(label)} if self.eeg else {}
            try:
                self.driver.connect(address, name, self._imu_cb(label), self._battery_cb(label),
                                    self._ppg_cb(label) if self.ppg else None, **extra)
            except Exception as e:  # noqa: BLE001
                log.warning("could not connect to headset %s (%s): %s", label, name, e)
                self._events.put(("connect_failed", label, str(e) or type(e).__name__))
                return
            self._label = label
            self.stats.reset()
            self._stats_since = self.clock()
            self._events.put(("connected", label))
        elif kind == "disconnect":
            self._drop()

    def _drop(self) -> None:
        if self._label is None:
            return
        if self.stats.imu or self.stats.eeg_chunks:
            self._log_stats()  # what this connection delivered since the last report
        label, self._label = self._label, None
        try:
            self.driver.disconnect()
        except Exception:  # noqa: BLE001 - the link may already be gone
            log.debug("disconnect from %s failed", label, exc_info=True)
        self._events.put(("disconnected", label))

    def _imu_cb(self, label: str) -> OnImu:
        def cb(kind: str, t: float, x: float, y: float, z: float) -> None:
            self._readings.append(ImuReading(label, kind, t, x, y, z))
            self.stats.imu += 1
            if kind == "gyro":
                self.stats.gyro(t)
        return cb

    def _battery_cb(self, label: str) -> OnBattery:
        def cb(percent: float, t: float) -> None:
            self._events.put(("battery", label, percent, t))
        return cb

    def _ppg_cb(self, label: str) -> OnPpg:
        def cb(t: float, ambient: float, infrared: float, red: float) -> None:
            self._ppg.append(PpgReading(label, t, ambient, infrared, red))
            self.stats.ppg += 1
        return cb

    def _eeg_cb(self, label: str) -> OnEeg:
        def cb(t: float, data: np.ndarray, lost_before: int) -> None:
            zeros = zero_rows(data)
            s = self.stats
            s.eeg_chunks += 1
            s.eeg_lost_chunks += lost_before
            for i, z in enumerate(zeros):
                s.eeg_zero_rows[i] += z
            if len(self._eeg) >= EEG_QUEUE_CHUNKS:  # main loop not reading: drop, report as lost
                self._eeg_overflow += 1
                return
            lost_before += self._eeg_overflow
            self._eeg_overflow = 0
            self._eeg.append(EegChunk(label, t, data, zeros, lost_before))
        return cb


# --- real headset ------------------------------------------------------------------------


class MuselslDriver:
    """Muse 2 through muselsl's `Muse` class and its bleak backend.

    All calls happen on the worker thread, which also runs muselsl's asyncio
    loop (in `pump`), so Bluetooth callbacks arrive on that thread.
    """

    # Battery normally arrives as telemetry. If none has come this long after
    # connecting, ask the headset for its status once (it reports "bp").
    ASK_STATUS_AFTER_S = 60.0

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        from muselsl import backends
        from muselsl.muse import Muse

        self._backends = backends
        self._Muse = Muse
        self.clock = clock
        self._muse = None
        self._connected_at = 0.0
        self._got_battery = False
        self._asked_status = False

    def scan(self, timeout_s: float) -> list[Seen]:
        devices = self._backends.BleakBackend().scan(timeout=timeout_s)
        return [Seen(d["name"], d["address"]) for d in devices if d["name"] and "Muse" in d["name"]]

    def connect(self, address: str, name: str, on_imu: OnImu, on_battery: OnBattery,
                on_ppg: OnPpg | None = None, on_eeg: OnEeg | None = None) -> None:
        def imu(kind: str):
            def cb(samples, timestamps):
                # muselsl stamps all three samples of a packet with the arrival
                # time; spread them back over the packet's 3 / 52 s.
                t_last = timestamps[-1]
                n = samples.shape[1]
                for i in range(n):
                    x, y, z = (float(v) for v in samples[:, i])
                    on_imu(kind, t_last - (n - 1 - i) / IMU_RATE_HZ, x, y, z)
            return cb

        def ppg(samples, _timestamps):
            # samples: rows ambient, infrared, red; one column per sample. muselsl's
            # timestamps count samples from connection time at a nominal 64 Hz, so
            # they fall behind real time with every dropped packet; stamp by arrival
            # instead, spread back over the chunk, as for the IMU.
            t_last = self.clock()
            n = samples.shape[1]
            for i in range(n):
                on_ppg(t_last - (n - 1 - i) / PPG_RATE_HZ, float(samples[0, i]), float(samples[1, i]),
                       float(samples[2, i]))

        last_counter: list[int | None] = [None]

        def eeg(samples, _timestamps):
            # samples: 5 rows (TP9, AF7, AF8, TP10, AUX) x 12, microvolts; muselsl
            # calls back on the AF7 packet, the last of each cycle, after storing
            # its 16-bit packet counter in `last_tm`. A jump in that counter means
            # whole cycles were lost (muselsl only shifts its own timestamps).
            # Stamped by arrival, as for PPG.
            counter = int(muse.last_tm)
            lost = 0 if last_counter[0] is None else (counter - last_counter[0] - 1) % 65536
            last_counter[0] = counter
            on_eeg(self.clock(), np.array(samples[:len(EEG_CHANNELS)], dtype=float), lost)

        def telemetry(t, battery, _fuel_gauge, _adc_volt, _temperature):
            self._got_battery = True
            on_battery(float(battery), t)

        def control(message):
            try:
                bp = json.loads(message).get("bp")
            except (ValueError, AttributeError):
                return
            if bp is not None:
                self._got_battery = True
                on_battery(float(bp), self.clock())

        muse = self._Muse(
            address,
            callback_acc=imu("acc"),
            callback_gyro=imu("gyro"),
            callback_telemetry=telemetry,
            callback_control=control,
            callback_ppg=ppg if on_ppg is not None else None,
            callback_eeg=eeg if on_eeg is not None else None,
            # p50 streams EEG too; without PPG the headset's own default (p21:
            # four EEG electrodes, no PPG) is left as it is.
            preset=PPG_PRESET if on_ppg is not None else None,
            backend="bleak",
            time_func=self.clock,
            name=name,
        )
        if not muse.connect(retries=0):
            raise ConnectError(f"could not connect to {name}")
        muse.start()
        if on_ppg is not None:
            # muselsl 2.5.3 only sets up the PPG sample counter on the first EEG
            # packet; with EEG off every PPG packet raised AttributeError
            # ('sample_index_ppg') inside its callback and no PPG ever arrived.
            # With EEG on, PPG can still arrive before the first EEG packet, so
            # this stays; the first EEG packet resetting the counter again is
            # harmless, as PPG is stamped by arrival.
            muse._init_timestamp_correction()
        self._muse = muse
        self._connected_at = self.clock()
        self._got_battery = False
        self._asked_status = False

    def pump(self, seconds: float) -> None:
        if self._muse is None:
            time.sleep(seconds)
            return
        self._muse.adapter.pump(seconds)
        if (not self._got_battery and not self._asked_status
                and self.clock() - self._connected_at > self.ASK_STATUS_AFTER_S):
            self._asked_status = True
            log.info("no battery telemetry yet; asking the headset for its status")
            self._muse.ask_control()
            self._muse.resume()  # make sure streaming continues after the query

    def disconnect(self) -> None:
        muse, self._muse = self._muse, None
        if muse is None:
            return
        try:
            muse.stop()
        finally:
            muse.disconnect()


# --- simulated headsets --------------------------------------------------------------------


class FakeDriver:
    """Simulated Muses for tests and `--sim-headsets`.

    `headsets` maps BLE name -> starting battery percent. A connected headset
    streams a virtual head at 52 Hz and drains its battery `drain_per_min`
    percent per minute. `lifted_after_s` simulates staff picking it up. With
    PPG on, it also streams a 64 Hz pulse at a steady heart rate per headset
    (`heart_bpm`), with some noise. With EEG on, it streams 256 Hz EEG on the
    four electrodes: a mix of 2, 6, 10, 20 and 38 Hz rhythms plus noise, the
    alpha (10 Hz) share slowly waxing and waning, with a per-headset mix
    (`eeg_amplitudes`). Off a head the electrodes read large slow drift
    (no contact). `first_data_after_s` delays the first sample after
    connecting, as a real Muse does.

    Each headset keeps its own virtual head across connections, as a real one
    stays where it is (on a visitor's head, on the stand) when its link drops.
    `head` and `streaming` let the simulator keyboard drive the connected one
    (`nc-engine --sim-headsets`); hold `lock` while changing the head, since
    `pump` steps it on the Bluetooth thread.
    """

    def __init__(
        self,
        headsets: dict[str, float],
        clock: Callable[[], float] = time.monotonic,
        realtime: bool = True,
        drain_per_min: float = 0.33,
        lifted_after_s: float | None = 3.0,
        battery_every_s: float = 10.0,
        first_data_after_s: float = 0.0,
    ):
        from .sim.head import VirtualHead

        self.battery = dict(headsets)
        self.switched_on = set(headsets)
        self.clock = clock
        self.realtime = realtime
        self.drain_per_min = drain_per_min
        self.lifted_after_s = lifted_after_s
        self.battery_every_s = battery_every_s
        self.first_data_after_s = first_data_after_s
        self.fail_connect: set[str] = set()
        self._head_cls = VirtualHead
        self._name: str | None = None
        self._head = None
        self._heads: dict[str, VirtualHead] = {}  # BLE name -> its virtual head
        self._dropped: str | None = None  # headset taken out of range with `streaming = False`
        self.lock = threading.RLock()
        self._t_next = 0.0
        self._connected_at = 0.0
        self._next_battery = 0.0
        self._on_imu: OnImu | None = None
        self._on_battery: OnBattery | None = None
        self._on_ppg: OnPpg | None = None
        self._t_next_ppg = 0.0
        self.heart_bpm = {n: 62.0 + (sum(map(ord, n)) % 25) for n in headsets}
        self._noise = random.Random(7)
        self._on_eeg: OnEeg | None = None
        self._t_next_eeg = 0.0
        # Microvolt amplitude of the delta, theta, alpha, beta, gamma rhythms, per headset.
        self.eeg_amplitudes = {
            n: (20.0, 9.0, 12.0 + (sum(map(ord, n)) % 7), 5.0, 2.0) for n in headsets}
        self._eeg_rng = np.random.default_rng(11)
        self._eeg_drift = np.zeros(len(EEG_CHANNELS))
        self.link_up = True  # set False to simulate the link dying

    @property
    def head(self):
        """The connected headset's virtual head, or None."""
        return self._head

    @property
    def streaming(self) -> bool:
        """False while a headset is out of range (set by the simulator's `c` key)."""
        return self._dropped is None

    @streaming.setter
    def streaming(self, on: bool) -> None:
        with self.lock:
            if not on and self._name is not None and self._dropped is None:
                # Out of range: data stops and reconnects fail until it is back.
                self._dropped = self._name
                self.link_up = False
                self.fail_connect.add(self._name)
            elif on and self._dropped is not None:
                self.fail_connect.discard(self._dropped)  # the manager's next retry succeeds
                self._dropped = None

    def address(self, name: str) -> str:
        return f"SIM-{name}"

    def scan(self, timeout_s: float) -> list[Seen]:
        if self.realtime:
            time.sleep(min(timeout_s, 0.5))
        return [Seen(n, self.address(n)) for n in sorted(self.switched_on) if n != self._name]

    def connect(self, address: str, name: str, on_imu: OnImu, on_battery: OnBattery,
                on_ppg: OnPpg | None = None, on_eeg: OnEeg | None = None) -> None:
        if name not in self.switched_on or name in self.fail_connect or address != self.address(name):
            raise ConnectError(f"{name} did not answer")
        if self.battery.get(name, 0.0) <= 0.0:
            raise ConnectError(f"{name} battery is empty")
        with self.lock:
            self._name = name
            if name not in self._heads:
                self._heads[name] = self._head_cls(seed=sum(map(ord, name)) & 0xFFFF, worn=False)
            self._head = self._heads[name]
            self._on_imu, self._on_battery, self._on_ppg = on_imu, on_battery, on_ppg
            self._on_eeg = on_eeg
            now = self.clock()
            self._connected_at = now
            self._t_next = now + self.first_data_after_s
            self._t_next_ppg = now + self.first_data_after_s
            self._t_next_eeg = now + self.first_data_after_s
            self._next_battery = now
            self._last_drain = now
            self.link_up = True
            self._lifted = False

    def pump(self, seconds: float) -> None:
        if self.realtime:
            time.sleep(seconds)
        with self.lock:
            self._pump()

    def _pump(self) -> None:
        if self._name is None or not self.link_up:
            return
        now = self.clock()
        if (not self._lifted and self.lifted_after_s is not None
                and now - self._connected_at >= self.lifted_after_s):
            self._lifted = True
            self._head.set_worn(True, now)  # the put-on motion reads as a lift
        while self._t_next <= now:
            acc, gyro = self._head.step(self._t_next)
            self._on_imu("acc", self._t_next, *map(float, acc))
            self._on_imu("gyro", self._t_next, *map(float, gyro))
            self._t_next += 1.0 / IMU_RATE_HZ
        if self._on_ppg is not None:
            beat_hz = self.heart_bpm.get(self._name, 70.0) / 60.0
            while self._t_next_ppg <= now:
                t = self._t_next_ppg
                phase = (t * beat_hz) % 1.0
                # Blood volume pulse: sharp rise, slow fall; less light comes back at the peak.
                pulse = math.exp(-((phase - 0.15) ** 2) / 0.004) + 0.4 * math.exp(-((phase - 0.45) ** 2) / 0.01)
                drift = 300.0 * math.sin(2 * math.pi * 0.1 * t)
                ir = 120_000.0 + drift - 2_000.0 * pulse + self._noise.gauss(0.0, 150.0)
                red = 60_000.0 + drift / 2 - 800.0 * pulse + self._noise.gauss(0.0, 100.0)
                self._on_ppg(t, 1_000.0 + self._noise.gauss(0.0, 20.0), ir, red)
                self._t_next_ppg += 1.0 / PPG_RATE_HZ
        if self._on_eeg is not None:
            # Whole chunks, delivered once their last sample is due.
            while self._t_next_eeg + (EEG_CHUNK - 1) / EEG_RATE_HZ <= now:
                t = self._t_next_eeg + np.arange(EEG_CHUNK) / EEG_RATE_HZ
                self._on_eeg(float(t[-1]), self._eeg_chunk(t), 0)
                self._t_next_eeg += EEG_CHUNK / EEG_RATE_HZ
        if now >= self._next_battery:
            drained = self.drain_per_min * (now - self._last_drain) / 60.0
            self._last_drain = now
            self.battery[self._name] = max(0.0, self.battery[self._name] - drained)
            self._on_battery(round(self.battery[self._name], 1), now)
            self._next_battery = now + self.battery_every_s
            if self.battery[self._name] <= 0.0:
                self.link_up = False  # dead headset: data stops

    def _eeg_chunk(self, t: np.ndarray) -> np.ndarray:
        """(4, len(t)) microvolts for the connected headset at times t."""
        n_ch = len(EEG_CHANNELS)
        rng = self._eeg_rng
        if not self._head.worn:
            # No skin contact: the electrodes float, wandering by up to a hundred
            # microvolts per sample, with heavy mains pickup; clipped at full scale.
            steps = rng.normal(0.0, 100.0, (n_ch, len(t)))
            walk = self._eeg_drift[:, None] + np.cumsum(steps, axis=1)
            walk = np.clip(walk, -700.0, 700.0)
            self._eeg_drift = walk[:, -1]
            return np.clip(walk + 300.0 * np.sin(2 * np.pi * 60.0 * t), -1000.0, 1000.0)
        self._eeg_drift[:] = 0.0
        delta, theta, alpha, beta, gamma = self.eeg_amplitudes.get(self._name, (20.0, 9.0, 14.0, 5.0, 2.0))
        alpha = alpha * (1.0 + 0.5 * np.sin(2 * np.pi * t / 20.0))  # waxes and wanes over 20 s
        phase = np.arange(n_ch)[:, None] * 0.7  # each electrode a little out of step
        sig = (delta * np.sin(2 * np.pi * 2.0 * t + phase) + theta * np.sin(2 * np.pi * 6.0 * t + phase)
               + alpha * np.sin(2 * np.pi * 10.0 * t + phase) + beta * np.sin(2 * np.pi * 20.0 * t + phase)
               + gamma * np.sin(2 * np.pi * 38.0 * t + phase))
        return sig + rng.normal(0.0, 3.0, (n_ch, len(t)))

    def disconnect(self) -> None:
        with self.lock:
            self._name = None
            self._head = None
