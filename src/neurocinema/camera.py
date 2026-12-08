"""Camera input: the camera bench's /nc/cam/* in, re-published by the engine.

The camera bench (bench/camera) does its own pointing and dwell selection and
sends its messages to the engine (camera.listen_port, default 7004). The
engine is the only program TouchDesigner talks to, so it re-publishes them on
its own outputs in the engine's layout, under /nc/cam/:

  bench sends                     engine publishes
  /state name                     /state name
  /target col row                 /state/target surface age_s   (surface as /nc/state/target)
  /selected col row               /state/selected surface age_s (the camera's own selection)
  /dwell x                        /progress/dwell x
  /pose yaw pitch roll            /pose (yaw wrapped to [-180, 180)), then /aimTile tile, /aimUv u v
  /event selected col row         /event selected surface
  /event ..., /calib ...          unchanged

with these changes:

  - /nc/cam/heartbeat and the bench's camera_started / camera_stopped events
    are not forwarded; the engine sends /nc/cam/event camera_connected on the
    first message and camera_lost after camera_stopped or stale_after_s of
    silence, then /nc/cam/state idle, /nc/cam/state/target -1 -1 and
    /nc/cam/progress/dwell 0, so no stale highlight stays on screen;
  - while the phase is watching, selections are blocked: the
    bench's /selected is dropped, /event selected becomes
    /nc/cam/event selected_ignored watching, and /state selected is sent as
    active;
  - the camera's selections are forgotten when it goes idle (a new visitor);
  - the bench's /dwell stops just below 1 when its dwell selects, and is not
    sent again until the next highlight: on its /selected the engine sends
    /nc/cam/progress/dwell 1.0, then 0 DWELL_DONE_S later;
  - the bench's legacy /nc/cam/aim, /highlight and /select are dropped;
  - /nc/cam/aimTile and /nc/cam/aimUv are worked out by the engine as
    /nc/aimTile and /nc/aimUv are (the camera's
    yaw is already in the room frame: 0 = straight at the middle screen).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer

from .engine import NO_SURFACE, Output, aim_args
from .room import wrap_deg
from .setups import COLUMNS
from .targets import Target
from .oscwatch import CAM, OscWatch

log = logging.getLogger(__name__)


class Selections:
    """The surfaces the camera bench selected during the current visitor's
    session, for the ages in /cam/state/target and /cam/state/selected.
    Cleared for a new visitor. (The headset side does not select.)"""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._at: dict[str, float] = {}
        self.last: str | None = None

    def add(self, surface: str, t: float) -> None:
        self._at[surface] = t
        self.last = surface

    def age(self, surface: str | None, now: float) -> float:
        """Seconds since `surface` was last selected; -1 = never (or no surface)."""
        t = self._at.get(surface) if surface is not None else None
        return -1.0 if t is None else round(max(0.0, now - t), 1)

    def target_args(self, surface: str | None, now: float) -> tuple[str, float]:
        return (surface or NO_SURFACE), self.age(surface, now)

    def selected_args(self, now: float) -> tuple[str, float]:
        return self.target_args(self.last, now)

# What the engine takes from the bench (after the prefix /nc/cam/).
FORWARD = ("state", "target", "dwell", "selected", "pose", "event", "calib")

# After the bench's dwell selects, /progress/dwell stays at 1.0 this long, then 0.
DWELL_DONE_S = 0.1


def surface_of(col: object, row: object) -> str | None:
    """The bench's `col row` as a surface ID ("1", "2.1"); None = no target."""
    col, row = str(col), str(row)
    if col == "none" or col not in COLUMNS:
        return None
    try:
        return (Target(col) if row == "none" else Target(col, row)).surface_id
    except KeyError:
        log.debug("camera: unknown row %r", row)
        return None


class CameraRelay:
    def __init__(self, out: Output, prefix: str, stale_after_s: float,
                 clock: Callable[[], float] = time.monotonic, watch: OscWatch | None = None,
                 room: dict | None = None):
        """`room`: the room for /cam/aimTile and /cam/aimUv (None: neither is sent)."""
        self.out = out
        self.room = room
        self.watch = watch
        self.cam = prefix.rstrip("/") + "/cam/"
        self.stale_after_s = stale_after_s
        self.clock = clock
        self.connected = False
        self._last_msg = 0.0
        self._state: str | None = None  # last state sent, for snapshots
        self._target: str | None = None  # surface aimed at
        self._dwell_done: float | None = None  # when the bench's dwell selected (0 still to send)
        self.selections = Selections()
        self._queue: queue.SimpleQueue[tuple[str, tuple]] = queue.SimpleQueue()
        self._server: BlockingOSCUDPServer | None = None

    # --- input --------------------------------------------------------------------------------

    def listen(self, host: str, port: int) -> None:
        """Receive the bench's messages on host:port (raises OSError if the port is taken)."""
        dispatcher = Dispatcher()
        dispatcher.set_default_handler(self.receive)
        self._server = BlockingOSCUDPServer((host, port), dispatcher)
        threading.Thread(target=self._server.serve_forever, name="osc-camera", daemon=True).start()
        host, port = self._server.server_address[:2]
        log.info("listening for the camera on %s:%d", host, port)

    def receive(self, address: str, *args: object) -> None:
        """Any thread: queue one message for the main loop."""
        if self.watch is not None:
            self.watch.record(CAM, address, args)
        self._queue.put((address, args))

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    # --- main loop ----------------------------------------------------------------------------

    def poll(self, phase: str) -> None:
        """Forward what arrived since the last call; notice a camera gone quiet."""
        now = self.clock()
        while True:
            try:
                address, args = self._queue.get_nowait()
            except queue.Empty:
                break
            self._handle(address, args, phase, now)
        if self._dwell_done is not None and now - self._dwell_done >= DWELL_DONE_S:
            self._dwell_done = None
            self._send("progress/dwell", 0.0)
        if self.connected and now - self._last_msg > self.stale_after_s:
            self._lose(f"nothing for {self.stale_after_s:g} s")

    def snapshot(self) -> None:
        """Re-send the camera's state, target and selection (for /nc/cmd/snapshot)."""
        if self.connected and self._state is not None:
            self._send("state", self._state)
            self._send_target(self.clock())
            self._send_selected(self.clock())

    def _handle(self, address: str, args: tuple, phase: str, now: float) -> None:
        if not address.startswith(self.cam):
            log.debug("camera port: ignoring %s", address)
            return
        name = address[len(self.cam):]
        event = str(args[0]) if name == "event" and args else None
        if event == "camera_stopped":
            if self.connected:
                self._lose("camera stopped")
            return
        self._last_msg = now
        if not self.connected:
            self.connected = True
            log.info("camera connected")
            self._send("event", "camera_connected")
        if name not in FORWARD or event == "camera_started":
            return
        watching = phase == "watching"
        if name == "selected":
            self._dwell_done = now
            self._send("progress/dwell", 1.0)  # the bench's last /dwell was just below 1
            surface = surface_of(*args[:2]) if len(args) >= 2 else None
            if not watching and surface is not None:
                self.selections.add(surface, now)
                self._send_selected(now)
                self._send_target(now)  # its age is now 0
            return
        if event == "selected":
            if watching:
                self._send("event", "selected_ignored", "watching")
            else:
                self._send("event", "selected", surface_of(*args[1:3]) or "-1")
            return
        if name == "state":
            state = str(args[0]) if args else "idle"
            if watching and state == "selected":
                state = "active"
            self._send_state(state)
            return
        if name == "target":
            surface = surface_of(*args[:2]) if len(args) >= 2 else None
            if surface is None and self._target is not None:
                self._dwell_done = None
                self._send("progress/dwell", 0.0)
            self._target = surface
            self._send_target(now)
            return
        if name == "dwell":
            self._dwell_done = None
            self._send("progress/dwell", *args)
            return
        yaw = None
        if name == "pose" and args:
            try:
                yaw = wrap_deg(float(args[0]))
                args = (yaw, *args[1:])
            except (TypeError, ValueError):
                pass
        self._send(name, *args)
        if yaw is not None and self.room is not None:
            try:
                pitch = float(args[1]) if len(args) > 1 else 0.0
            except (TypeError, ValueError):
                pitch = 0.0
            tile, u, v = aim_args(self.room, yaw, pitch)
            self._send("aimTile", tile)
            self._send("aimUv", u, v)

    def _lose(self, why: str) -> None:
        self.connected = False
        log.info("camera lost (%s)", why)
        self._send("event", "camera_lost")
        self._send_state("idle")
        self._target = None
        self._dwell_done = None
        self._send_target(self.clock())
        self._send("progress/dwell", 0.0)

    def _send_state(self, state: str) -> None:
        if state == "idle" and self.selections.last is not None:
            self.selections.clear()  # a new visitor starts with nothing selected
            self._send_selected(self.clock())
        self._state = state
        self._send("state", state)

    def _send_target(self, now: float) -> None:
        self._send("state/target", *self.selections.target_args(self._target, now))

    def _send_selected(self, now: float) -> None:
        self._send("state/selected", *self.selections.selected_args(now))

    def _send(self, name: str, *args: object) -> None:
        self.out.send(self.cam + name, *args)
