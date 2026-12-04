"""The interaction state machine.

    DISCONNECTED ──data──► IDLE ──motion──► IN_HANDS ──/cmd/recalibrate──► CALIBRATING ──2 s still──► ACTIVE
                                                  (or /cmd/start)

    ACTIVE ──shake──► RESETTING ──still, or timeout──► ACTIVE
    IN_HANDS ──on its stand for idle_still_s──► IDLE
    ACTIVE, RESETTING ──/cmd/handover──► IN_HANDS
    ACTIVE, RESETTING ──not worn (as still as the stand)──► IDLE
    any state ──no data──► DISCONNECTED ──data, mid-session──► IN_HANDS

IN_HANDS: off its stand and moving, but nobody calibrated. Visitors pass the
headset on between film chapters, so by default calibration starts only when
TouchDesigner says so (/cmd/recalibrate or /cmd/start), never on motion.
A headset back with data mid-session also lands in IN_HANDS.

Calibration mode (`auto_calibrate`; starts from `interaction.auto_calibrate`,
switched while running by /cmd/auto_calibrate 0|1 or the status page, sent as
/auto_calibrate): when on, for running without TouchDesigner, IN_HANDS goes
straight on to CALIBRATING. That calibration was not asked for, so it is
checked: if the stillness it calibrated on was as quiet as that headset's
stand (handled on the stand, then left there) it is rejected and the engine
goes back to IDLE, so the stand pose is never taken for "straight ahead". A
calibration someone asked for (/cmd/recalibrate, /cmd/start, the status page)
is never rejected that way: a very still head can be as quiet as a stand.

A nod that selects is an event, not a state: the engine stays ACTIVE, and
further nods are ignored (and the target held) for `interaction.nod_cooldown_s`.

After a headset swap (staff confirm it by lifting it) IDLE does not wake on
motion until the headset has lain on its stand long enough to learn its bias
(and stand noise), or `interaction.swap_stand_timeout_s` has passed.

The engine is driven by samples (`process`) and by the clock (`tick`); it does
no I/O itself beyond calling `out.send(address, *args)`, which keeps it
deterministic and testable.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from typing import Protocol

import numpy as np

from .config import Config, ConfigError, TargetsConfig, repo_path, room_path
from .fusion import CalibrationError, Calibrator, NoiseFloor, make_fusion
from .gestures import Gesture, OscillationDetector
from .room import RoomError, load_room, wall_aim, wrap_deg
from .samples import ImuSample
from .standnoise import StandNoiseStore
from .setups import SelectionSetup, SetupError, load_setups, startup_name
from .targets import Target, TargetTracker

log = logging.getLogger(__name__)


class State(StrEnum):
    DISCONNECTED = "disconnected"
    IDLE = "idle"
    IN_HANDS = "in_hands"
    CALIBRATING = "calibrating"
    ACTIVE = "active"
    RESETTING = "resetting"


class Phase(StrEnum):
    # Set by TouchDesigner from the film timeline. Nods only select while
    # choosing; EEG band powers (Layer C, app.py) are only sent while watching.
    CHOOSING = "choosing"
    WATCHING = "watching"


# States in which a visitor is wearing a calibrated headset.
_TRACKING = (State.ACTIVE, State.RESETTING)
# States that belong to a visitor's session (resumed, as IN_HANDS, after a short dropout).
_SESSION = (State.IN_HANDS, State.CALIBRATING, *_TRACKING)
# Entering these drops the target (/state/target -1 -1).
_CLEARS_TARGET = (State.IN_HANDS, State.CALIBRATING, State.IDLE, State.DISCONNECTED, State.RESETTING)


class Output(Protocol):
    def send(self, address: str, *args: object) -> None: ...


def aim_room(t: TargetsConfig) -> dict:
    """The room /aimTile and /aimUv are worked out in: the room file `t` picks (also with
    from_room = false, where the screens' yaws come from [targets] instead),
    else the default room, with a warning."""
    try:
        return load_room(room_path(t))
    except (ConfigError, RoomError) as e:
        log.warning("aim: %s; using the default room", e)
        return load_room(None)


def aim_args(room: dict, yaw_deg: float, pitch_deg: float) -> tuple[int, float, float]:
    """tile (for /aimTile), u, v (for /aimUv); see room.wall_aim."""
    a = wall_aim(room, yaw_deg, pitch_deg)
    return a.tile, round(a.u, 4), round(a.v, 4)


def _flag(value: object) -> bool | None:
    """An OSC on/off argument: 1/0, true/false, "on"/"off"; None if neither."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if text in ("1", "true", "on", "yes"):
        return True
    if text in ("0", "false", "off", "no"):
        return False
    return None


NO_SURFACE = "-1"  # /state/target and /state/selected with nothing there


class Selections:
    """The surfaces selected during the current visitor's session, for the
    ages in /state/target and /state/selected. Cleared for a new visitor."""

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


class Engine:
    def __init__(self, cfg: Config, out: Output, setups: dict[str, SelectionSetup] | None = None):
        """`setups`: the selection setups (default: loaded from targets.setups_file)."""
        self.cfg = cfg
        self.out = out
        self.p = cfg.osc.prefix
        self.fusion = make_fusion(cfg.imu)
        self.setups = setups if setups is not None else load_setups(cfg.targets)
        self.setup_name = startup_name(cfg.targets, self.setups)
        log.info("selection setup %s: %s", self.setup_name, self.setups[self.setup_name].describe())
        self.targets = TargetTracker(cfg.targets, self.setups[self.setup_name])
        self.nod = OscillationDetector("nod", cfg.gestures.nod)
        self.shake = OscillationDetector("shake", cfg.gestures.shake)
        self.calibrator = Calibrator(cfg.calibration.still_s)
        self.room = aim_room(cfg.targets)  # for /aimTile, /aimUv
        self.phase = Phase(cfg.interaction.start_phase)
        self.state = State.DISCONNECTED
        self.state_since: float | None = None  # None until the first state change
        self.connected = False
        self.headset: str | None = None  # identity of the connected headset, if the source knows it
        self._resume_session = False
        self._calibration_slow_sent = False
        self._idle_still_since: float | None = None
        # Each headset's gyro noise lying on its stand, kept across reconnects.
        self._floors: dict[str | None, NoiseFloor] = {}
        ic = cfg.interaction
        self._stand_noise = StandNoiseStore(
            repo_path(ic.stand_noise_file) if ic.stand_noise_file else None, ic.idle_gyro_std_max_dps)
        self._ble_names = dict(cfg.headsets.entries())  # registry label -> Bluetooth name
        self._next_floor_save = 0.0
        self._idle_tilt_since: float | None = None
        self._reset_still_since: float | None = None
        # After a headset swap: when the wait for the stand began (None = not
        # waiting), the stand time seen since, and the last tick it counted from.
        self._swap_since: float | None = None
        self._swap_stand_s = 0.0
        self._swap_tick: float | None = None
        self._swap_moved = False  # picked up while waiting for the stand (shown on the page)
        # /state/target goes out at most once per tick: a burst of samples (the Muse
        # sends 3 at a time) can cross a boundary and back, or change column and
        # then row, and TouchDesigner must not see the in-between targets.
        self._sent_target: Target | None = None
        self._target_pending = False
        self.selections = Selections()
        self._now = 0.0  # latest sample or tick time, for the ages
        self._next_pose = 0.0
        self._next_snapshot = 0.0
        # For /calib/imu: when calibration happened, yaw corrected since, clipped samples then.
        self._calib_t: float | None = None
        self._yaw_corrected = 0.0
        self._clipped_at_calib = 0
        self._next_calib = 0.0
        # Progresses whose change just completed: sent as 1.0 once (see _complete).
        self._completed: set[str] = set()
        # When the last nod selected (None = none since ACTIVE began): nods are
        # ignored and the target held for interaction.nod_cooldown_s after it.
        self._selected_at: float | None = None
        # Calibration mode: IN_HANDS calibrates by itself (no TouchDesigner).
        self.auto_calibrate = cfg.interaction.auto_calibrate
        # The calibration under way was started by the engine itself (auto
        # mode), not asked for: only those are checked against the stand.
        self._calib_auto = False
        # Counts visitors' sessions ended (back to IDLE, or handed over): the
        # app clears its EEG and heart history when this changes.
        self.sessions_ended = 0

    # --- inputs -------------------------------------------------------------

    def process(self, s: ImuSample) -> None:
        self.fusion.update(s)
        t = s.t
        self._now = max(self._now, t)

        if self.state == State.CALIBRATING:
            self.calibrator.add(s, self.fusion.stillness.is_still())
            if self.calibrator.ready(t):
                self._finish_calibration(t)
            return

        if s.kind != "gyro":
            return

        if self.state == State.IDLE:
            w = self.fusion.last_gyro
            moving = w is not None and float(np.linalg.norm(w - self.fusion.bias)) > self.cfg.interaction.wake_dps
            if self._swap_since is not None:  # a swapped-in headset: the staff lift, not a visitor
                if moving and not self._swap_moved:
                    self._swap_moved = True
                    log.info("headset %s picked up before it lay on its stand: ignored (it waits for the "
                             "stand, or Calibrate now)", self.headset)
                return
            if moving:
                self._to_in_hands(t, "motion while idle")
            return

        if self.state not in _TRACKING:
            return

        f = self.fusion
        nod = self.nod.update(t, f.pitch_rate, f.yaw_rate)
        shake = self.shake.update(t, f.yaw_rate, f.pitch_rate)
        if shake is not None:
            self._on_shake(shake)
        elif nod is not None:
            self._on_nod(nod)

        # Hold the area (top/bottom, with areas = "split") while a nod may be
        # under way, so its pitch swing does not flip the highlight. The column
        # keeps tracking: nods barely yaw. Right after a selection the target
        # is held as it was (the nod cooldown).
        if self.state == State.ACTIVE and not self._cooling_down(t):
            if self.targets.update(t, f.yaw_deg, f.pitch_deg, hold_row=self.nod.busy):
                self._target_pending = True

    def tick(self, now: float) -> None:
        ic = self.cfg.interaction
        self._now = max(self._now, now)
        self._flush_target()

        if self.state == State.RESETTING:
            if self.fusion.stillness.is_still():
                if self._reset_still_since is None:
                    self._reset_still_since = now
            else:
                self._reset_still_since = None
            settled = (
                self._reset_still_since is not None
                and now - self._reset_still_since >= ic.reset_settle_s
            )
            if settled or now - self.state_since >= ic.reset_timeout_s:
                self._apply_reset(now, "shake")

        elif self.state == State.CALIBRATING:
            if (not self._calibration_slow_sent
                    and now - self.state_since >= self.cfg.calibration.slow_after_s):
                self._calibration_slow_sent = True
                self._event("calibration_slow")

        if self.state in _TRACKING:
            self._check_not_worn(now)
        elif self.state == State.IN_HANDS:
            self._check_not_worn(now, tilt=False)  # not calibrated: no pose to tilt from
        elif self.state == State.IDLE:
            on_stand = self._learn_floor(now)
            if self._swap_since is not None:
                self._wait_for_stand(now, on_stand)

        if now >= self._next_pose:
            self._next_pose = now + 1.0 / self.cfg.osc.pose_rate_hz
            self._emit_continuous(now)

        if now >= self._next_snapshot:
            self._next_snapshot = now + 1.0 / self.cfg.osc.snapshot_rate_hz
            self.emit_snapshot()

        if now >= self._next_calib:
            self.emit_calibration(now)

    def on_connection(self, connected: bool, now: float, headset: str | None = None) -> None:
        """Data started or stopped. `headset` identifies the headset (None = unknown)."""
        if connected == self.connected:
            return
        self.connected = connected
        if not connected:
            self._resume_session = self.state in _SESSION
            self._set_state(State.DISCONNECTED, now, "no data from headset")
            return
        # The gap invalidates the orientation: start again. The bias learned
        # off the head belongs to the headset, so it survives if it is the same one.
        same = headset is not None and headset == self.headset
        swapped = headset is not None and headset != self.headset
        if headset != self.headset:
            log.info("headset %s -> %s", self.headset or "?", headset or "?")
        self.headset = headset
        self.fusion.reset(keep_idle_bias=same)
        self.nod.reset()
        self.shake.reset()
        if self._resume_session:
            self._to_in_hands(now, "headset back during a session")
        else:
            if swapped and self.cfg.interaction.swap_stand_timeout_s > 0:
                # Staff confirm a swap by lifting the headset: that lift (and
                # the staff hand) must not calibrate. Wait for the stand.
                self._swap_since, self._swap_stand_s, self._swap_tick = now, 0.0, None
                self._swap_moved = False
                log.info("headset %s swapped in: idle until it lies on its stand", headset)
            self._set_state(State.IDLE, now, "headset connected")

    def command(self, name: str, args: tuple, now: float) -> None:
        """Commands from TouchDesigner (/<prefix>/cmd/<name>)."""
        if name in ("start", "recalibrate"):
            if self.connected:
                self._start_calibration(now, f"command {name}", auto=False)
        elif name == "reset":
            # From IN_HANDS only with a calibration still held (after a handover).
            if self.fusion.calibrated and self.state in (*_TRACKING, State.IDLE, State.IN_HANDS):
                self._apply_reset(now, "command")
        elif name == "handover":
            # End of a chapter: the visitor's session ends, the headset changes hands.
            if self.state in _TRACKING:
                self._to_in_hands(now, "command handover")
        elif name == "auto_calibrate":
            on = _flag(args[0]) if args else None
            if on is None:
                log.warning("ignoring /cmd/auto_calibrate %r (expected 0 or 1)", args)
                return
            self.set_auto_calibrate(on, now)
        elif name == "idle":
            if self.connected:
                self._set_state(State.IDLE, now, "command idle")
        elif name == "phase":
            value = str(args[0]) if args else ""
            try:
                phase = Phase(value)
            except ValueError:
                log.warning("ignoring /cmd/phase %r (expected choosing|watching)", value)
                return
            if phase != self.phase:
                self.phase = phase
                log.info("phase -> %s", phase.value)
                self.out.send(f"{self.p}/phase", phase.value)
        elif name == "ping":
            self.out.send(f"{self.p}/pong", *args)
        elif name == "snapshot":
            self.emit_snapshot()
            self.emit_calibration(now)
        elif name == "setup":
            self._command_setup(str(args[0]) if args else "")
        else:
            log.warning("unknown command %r", name)

    def set_auto_calibrate(self, on: bool, now: float) -> None:
        """Switch the calibration mode (see the module docstring)."""
        if on != self.auto_calibrate:
            self.auto_calibrate = on
            log.info("calibration mode -> %s", "auto (on pickup)" if on else "on command (TouchDesigner)")
            self._emit_auto_calibrate()
            if on and self.state == State.IN_HANDS:
                self._start_calibration(now, "auto_calibrate switched on", auto=True)

    def _command_setup(self, name: str) -> None:
        """/cmd/setup <name>: switch selection setup. No name: re-read the
        setups file and re-apply the active one. Yaw, calibration and state
        are untouched; the target starts again from none."""
        if not name:
            try:
                setups = load_setups(self.cfg.targets)
            except SetupError as e:
                log.warning("ignoring /cmd/setup: %s", e)
                return
            if self.setup_name not in setups:
                log.warning("setup %s is gone from the file; keeping it", self.setup_name)
                setups[self.setup_name] = self.setups[self.setup_name]
            self.setups = setups
            log.info("selection setups re-read: %s", ", ".join(setups))
            self.switch_setup(self.setup_name, force=True)
            return
        if name not in self.setups:
            log.warning("ignoring /cmd/setup %r (have %s)", name, ", ".join(self.setups))
            return
        self.switch_setup(name)

    def switch_setup(self, name: str, force: bool = False) -> None:
        setup = self.setups[name]
        if force or name != self.setup_name or setup != self.targets.setup:
            self.setup_name = name
            self.targets.set_setup(setup)
            self._sent_target, self._target_pending = None, False
            log.info("selection setup %s: %s", name, setup.describe())
            self.out.send(f"{self.p}/state/target", *self.selections.target_args(None, self._now))
            self._event("setup", name)
        self._emit_setup()

    # --- transitions ----------------------------------------------------------

    def _to_in_hands(self, now: float, reason: str) -> None:
        """Into IN_HANDS; in auto mode straight on to calibrating."""
        self._set_state(State.IN_HANDS, now, reason)
        if self.auto_calibrate:
            self._start_calibration(now, "auto_calibrate", auto=True)

    def _start_calibration(self, now: float, reason: str, auto: bool) -> None:
        # A command during an automatic calibration makes it an asked-for one.
        self._calib_auto = auto
        self._set_state(State.CALIBRATING, now, reason)

    def _set_state(self, new: State, now: float, reason: str) -> None:
        if new == self.state:
            return
        log.info("state %s -> %s (%s)", self.state.value, new.value, reason)
        if self.state == State.IDLE:
            self._save_floor()  # what was learned on the stand, before it moves
        if new not in _CLEARS_TARGET:
            self._flush_target()  # the target as it stands goes out before the new state
        # Back to IDLE, or handed over (tracking -> IN_HANDS): this visitor is done.
        session_over = new == State.IDLE or (new == State.IN_HANDS and self.state in _TRACKING)
        if session_over:
            self.sessions_ended += 1
        self.state = new
        self.state_since = now
        self.fusion.learn_idle_bias = new == State.IDLE
        if new in _SESSION:
            self._swap_since = None  # calibrating anyway (e.g. staff pressed calibrate)
        if new == State.CALIBRATING:
            self.calibrator.reset()
            self._calibration_slow_sent = False
        if new in _CLEARS_TARGET:
            self._clear_target()
        if session_over and self.selections.last is not None:
            self.selections.clear()  # the next visitor starts with nothing selected
            self._emit_selected()
        if new == State.RESETTING:
            self._reset_still_since = None
        if new != State.ACTIVE:
            self._selected_at = None  # the nod cooldown ends with ACTIVE
        if new in (State.ACTIVE, State.IN_HANDS):
            self._idle_still_since = None
            self._idle_tilt_since = None
        if new == State.ACTIVE:
            self.nod.reset()
            self.shake.reset()
        self.out.send(f"{self.p}/state", new.value)

    def _finish_calibration(self, t: float) -> None:
        # Started by the engine itself (auto mode) and still, but as quiet as
        # this headset on its stand: it was handled on the stand and is lying
        # there again, not on a head. Calibrating now would take the stand pose
        # for "looking straight ahead" for the visitor who picks it up. Not for
        # a calibration someone asked for: a very still head can be that quiet
        # (0.39 deg/s against a 0.41 line, headset E, 2026-12-04).
        spread, quiet = self.fusion.spread.std(), self.stand_quiet_dps()
        if self._calib_auto and spread is not None and quiet is not None and spread < quiet:
            log.info("calibration rejected: gyro spread %.2f deg/s below %.2f, still on the stand",
                     spread, quiet)
            self._set_state(State.IDLE, t, "calibrated on the stand, not on a head")
            return
        gyro_mean, acc_mean = self.calibrator.result()
        try:
            self.fusion.calibrate(gyro_mean, acc_mean)
        except CalibrationError as e:
            log.warning("calibration rejected: %s", e)
            self.calibrator.reset()
            return
        log.info("calibrated: bias=%s deg/s (from %s)",
                 np.round(self.fusion.bias, 2).tolist(), self.fusion.bias_source)
        self.targets.reset()
        self._calib_t, self._yaw_corrected = t, 0.0
        self._clipped_at_calib = self.fusion.clipped_samples
        self._event("calibrated")
        self.emit_calibration(t)
        self._complete("calibration")
        self._set_state(State.ACTIVE, t, "calibrated")

    def _apply_reset(self, now: float, why: str) -> None:
        self._yaw_corrected += abs(self.fusion.yaw_deg)
        self.fusion.zero_yaw()
        self._clear_target()
        log.info("yaw zeroed (%s)", why)
        self._event("reset")
        if self.state == State.RESETTING:
            self._complete("recentre")
        self._set_state(State.ACTIVE, now, f"reset by {why}")

    def _on_shake(self, g: Gesture) -> None:
        self._event("shake")
        if self.state == State.ACTIVE:
            self._set_state(State.RESETTING, g.t, "shake")

    def _cooling_down(self, t: float) -> bool:
        """Within interaction.nod_cooldown_s of the last selection."""
        return self._selected_at is not None and t - self._selected_at < self.cfg.interaction.nod_cooldown_s

    def _on_nod(self, g: Gesture) -> None:
        self._event("nod")
        if self.state != State.ACTIVE:
            return
        if self._cooling_down(g.t):
            self._event("nod_ignored", "cooldown")  # e.g. a double nod: one selection
            return
        if self.phase != Phase.CHOOSING:
            self._event("nod_ignored", "watching")
            return
        # What the visitor was looking at when the nod began, not now.
        target, since = self.targets.at(g.onset)
        if target is None or since is None:
            self._event("nod_ignored", "no_target")
            return
        if g.onset - since < self.cfg.interaction.min_dwell_s:
            self._event("nod_ignored", "dwell")
            return
        self._select(target, g.t)

    def _select(self, target: Target, t: float) -> None:
        centre = self.targets.column_centre(target.column)
        before = self.fusion.yaw_deg
        self.fusion.reanchor_yaw(centre, self.cfg.interaction.reanchor_gain)
        self._yaw_corrected += abs(self.fusion.yaw_deg - before)
        log.info("selected %s", target)
        self._flush_target()
        self.selections.add(target.surface_id, t)
        self._emit_selected()
        self._emit_target()  # its age is now 0
        self._event("selected", target.surface_id)
        self._selected_at = t  # stays ACTIVE; the cooldown starts

    @property
    def awaiting_stand(self) -> bool:
        """A swapped-in headset, idle until it has lain on its stand."""
        return self._swap_since is not None

    @property
    def floor(self) -> NoiseFloor:
        """The connected headset's stand noise floor."""
        if self.headset not in self._floors:
            self._floors[self.headset] = NoiseFloor(
                self.cfg.interaction.idle_floor_min_s,
                saved=self._stand_noise.get(self._floor_key()))
        return self._floors[self.headset]

    def _floor_key(self) -> str | None:
        """The connected headset's key in the stand noise file: its Bluetooth
        name when the registry knows it, else the source's id."""
        return self._ble_names.get(self.headset, self.headset) if self.headset else None

    _FLOOR_SAVE_EVERY_S = 30.0

    def _save_floor(self) -> None:
        floor = self.floor
        if floor.learned:
            self._stand_noise.put(self._floor_key(), floor.value(), floor.learned_s)

    def _learn_floor(self, now: float) -> bool:
        """Learn the stand noise while lying on the stand; True if it is now."""
        # Lying on the stand: still, and quieter than any head. A hand holding
        # it still stays above the cap.
        spread = self.fusion.spread.std()
        on_stand = (spread is not None and spread < self.cfg.interaction.idle_gyro_std_max_dps
                    and self.fusion.stillness.is_still())
        if on_stand:
            self.floor.add(now, spread)
        if self.floor.learned and now >= self._next_floor_save:
            self._next_floor_save = now + self._FLOOR_SAVE_EVERY_S
            self._save_floor()
        return on_stand

    def swap_stand_needed_s(self) -> float:
        """Stand time a swapped-in headset needs before a visitor can wake it:
        enough for the idle bias, and for the stand noise if none is known."""
        c, ic = self.cfg.imu, self.cfg.interaction
        if self.floor.value() is None:
            return max(c.idle_bias_min_s, ic.idle_floor_min_s)
        return c.idle_bias_min_s

    def _wait_for_stand(self, now: float, on_stand: bool) -> None:
        if on_stand and self._swap_tick is not None:
            self._swap_stand_s += now - self._swap_tick
        self._swap_tick = now
        if self._swap_stand_s >= self.swap_stand_needed_s():
            log.info("headset %s rested %.0f s on its stand: ready for a visitor",
                     self.headset, self._swap_stand_s)
            self._swap_since = None
        elif now - self._swap_since >= self.cfg.interaction.swap_stand_timeout_s:
            log.warning("headset %s never lay still on its stand within %.0f s of the swap; "
                        "a visitor's motion wakes it now (bias from the head)",
                        self.headset, self.cfg.interaction.swap_stand_timeout_s)
            self._swap_since = None

    def stand_quiet_dps(self) -> float | None:
        """Below this gyro spread the headset counts as lying on a stand (None =
        no floor learned yet for this headset, or the rule is off)."""
        ic = self.cfg.interaction
        floor = self.floor.value()
        if floor is None or ic.idle_gyro_std_max_dps <= 0:
            return None
        return min(ic.idle_floor_factor * floor, ic.idle_gyro_std_max_dps)

    def _check_not_worn(self, now: float, tilt: bool = True) -> None:
        """To IDLE when lying as still as the stand for idle_still_s (from
        tracking or IN_HANDS), or (`tilt`) tilted off the calibration pose."""
        ic = self.cfg.interaction
        spread = self.fusion.spread.std()
        quiet = self.stand_quiet_dps()
        if spread is not None and quiet is not None and spread < quiet:
            if self._idle_still_since is None:
                self._idle_still_since = now
            elif now - self._idle_still_since >= ic.idle_still_s:
                self._complete("putdown")
                self._set_state(State.IDLE, now, "no motion at all (headset off?)")
                return
        else:
            self._idle_still_since = None
        if not tilt:
            return

        # Off by default (0): a headset left balanced oddly on its stand, or a
        # visitor tilting far, made it brittle.
        tilt = self.fusion.tilt_from_calibration_deg() if ic.idle_tilt_deg > 0 else None
        if tilt is not None and tilt > ic.idle_tilt_deg:
            if self._idle_tilt_since is None:
                self._idle_tilt_since = now
            elif now - self._idle_tilt_since >= ic.idle_tilt_s:
                self._set_state(State.IDLE, now, f"tilted {tilt:.0f} deg (headset off?)")
        else:
            self._idle_tilt_since = None

    # --- outputs --------------------------------------------------------------

    def _event(self, name: str, *args: object) -> None:
        log.info("event %s %s", name, " ".join(map(str, args)))
        self.out.send(f"{self.p}/event", name, *args)

    def _emit_auto_calibrate(self) -> None:
        """/auto_calibrate 0|1: the calibration mode (1 = on pickup, no TouchDesigner)."""
        self.out.send(f"{self.p}/auto_calibrate", int(self.auto_calibrate))

    def _emit_setup(self) -> None:
        """/setup name l_lo l_hi m_lo m_hi r_lo r_hi c_l c_m c_r split max areas:
        the active selection setup, yaw ranges, centres and pitch (degrees),
        and its area layout ("full" or "split")."""
        self.out.send(f"{self.p}/setup", *self.targets.setup.osc_args())

    def _flush_target(self) -> None:
        """Send /state/target if the target changed since the last one sent."""
        if self._target_pending:
            self._target_pending = False
            if self.targets.current != self._sent_target:
                self._emit_target()

    def _emit_target(self) -> None:
        """/state/target surface age_s: the surface aimed at (hysteresis
        included: what a nod would select), "-1" for none, and the seconds
        since it was last selected (-1 = not this session)."""
        t = self.targets.current
        self._sent_target, self._target_pending = t, False
        surface = t.surface_id if t is not None else None
        self.out.send(f"{self.p}/state/target", *self.selections.target_args(surface, self._now))

    def _emit_selected(self) -> None:
        """/state/selected surface age_s: the last surface selected this
        session ("-1" -1 = none yet), and the seconds since."""
        self.out.send(f"{self.p}/state/selected", *self.selections.selected_args(self._now))

    def _clear_target(self) -> None:
        self.targets.reset()
        self._target_pending = False
        if self._sent_target is not None:
            self._emit_target()

    PROGRESS = ("calibration", "dwell", "putdown", "recentre")

    def progress(self, now: float) -> dict[str, float]:
        """How far along each pending transition is, 0..1 (0 = not under way).

        calibration: calibrating -> active (still for calibration.still_s).
        dwell: in active, time facing the target / min_dwell_s (1 = a nod selects).
        putdown: tracking or in_hands -> idle (as still as the stand for idle_still_s).
        recentre: resetting -> active (still for reset_settle_s, or the timeout).
        """
        ic = self.cfg.interaction
        p = dict.fromkeys(self.PROGRESS, 0.0)
        if self.state == State.CALIBRATING:
            p["calibration"] = self.calibrator.progress(now)
        if self.state == State.ACTIVE and not self._cooling_down(now):
            p["dwell"] = self.targets.dwell(now) / max(ic.min_dwell_s, 1e-6)
        if self.state in (*_TRACKING, State.IN_HANDS) and self._idle_still_since is not None:
            p["putdown"] = (now - self._idle_still_since) / max(ic.idle_still_s, 1e-6)
        if self.state == State.RESETTING:
            settle = (0.0 if self._reset_still_since is None
                      else (now - self._reset_still_since) / max(ic.reset_settle_s, 1e-6))
            p["recentre"] = max(settle, (now - self.state_since) / max(ic.reset_timeout_s, 1e-6))
        return {k: round(min(1.0, max(0.0, v)), 3) for k, v in p.items()}

    def _complete(self, name: str) -> None:
        """`name`'s change has happened: its progress goes out as 1.0 on the
        next frame, then 0 as usual. The state switches on the step the change
        completes, before the frame is sent, so without this the last value
        sent would be the one a frame earlier, just below 1."""
        self._completed.add(name)

    def _emit_continuous(self, now: float) -> None:
        # Every progress, always: an OSC In CHOP keeps the last value it got,
        # so one that stopped being sent would stay stuck where it was.
        for name, value in self.progress(now).items():
            self.out.send(f"{self.p}/progress/{name}", 1.0 if name in self._completed else value)
        self._completed.clear()
        if self.state in _TRACKING:
            f = self.fusion
            self.out.send(f"{self.p}/pose", round(wrap_deg(f.yaw_deg), 2), round(f.pitch_deg, 2), round(f.roll_deg, 2))
            tile, u, v = aim_args(self.room, f.yaw_deg, f.pitch_deg)
            self.out.send(f"{self.p}/aimTile", tile)
            self.out.send(f"{self.p}/aimUv", u, v)

    CALIB_EVERY_S = 5.0

    def emit_calibration(self, now: float) -> None:
        """What calibration set, for the viewer (on calibration and every 5 s).

        /calib/imu  backend bias_source bias_dps since_s yaw_corrected_deg clipped
          since_s = -1 before calibration; yaw_corrected_deg = |re-anchoring| +
          |shake resets| since calibration (large = the yaw drifted);
          clipped = gyro samples at full scale since calibration.
        /calib/room  from_room room_hash left middle right lo left|middle middle|right hi
          screen centres and column bounds in degrees; room_hash = the room
          file's first 12 hex digits of SHA-1 ("" when from_room = 0).
        /setup  the active selection setup (see _emit_setup).
        """
        self._next_calib = now + self.CALIB_EVERY_S
        f, t = self.fusion, self.cfg.targets
        since = -1.0 if self._calib_t is None or not f.calibrated else round(now - self._calib_t, 1)
        self.out.send(f"{self.p}/calib/imu", self.cfg.imu.backend, f.bias_source,
                      round(float(np.linalg.norm(f.bias)), 3), since, round(self._yaw_corrected, 1),
                      int(f.clipped_samples - self._clipped_at_calib) if since >= 0 else 0)
        self.out.send(f"{self.p}/calib/room", int(t.from_room), t.room_hash,
                      *(round(v, 2) for v in (t.left_yaw_deg, t.middle_yaw_deg, t.right_yaw_deg)),
                      *(round(v, 2) for v in t.bounds()))
        self._emit_setup()

    def status(self, now: float) -> dict:
        """What the status page shows: state, calibration, and the numbers the
        "headset put down" rules look at (`App` copies it for the page's thread)."""
        f, ic = self.fusion, self.cfg.interaction
        motion = f.stillness.gyro_range()
        spread = f.spread.std()
        floor, quiet = self.floor.value(), self.stand_quiet_dps()
        tilt = f.tilt_from_calibration_deg() if f.calibrated else None
        tracking = self.state in _TRACKING
        return {
            "state": self.state.value,
            "state_s": None if self.state_since is None else round(now - self.state_since, 1),
            "connected": self.connected,
            "phase": self.phase.value,
            "auto_calibrate": self.auto_calibrate,
            "setup": self.setup_name,
            "backend": self.cfg.imu.backend,
            "calibrated": f.calibrated,
            "calibrated_s_ago": (round(now - self._calib_t) if f.calibrated and self._calib_t is not None
                                 else None),
            "calibration_progress": (round(self.calibrator.progress(now), 2)
                                     if self.state == State.CALIBRATING else None),
            "bias_source": f.bias_source,
            "bias_dps": [round(float(v), 2) for v in f.bias],
            "bias_limit_dps": self.cfg.imu.vqf_bias_clip_dps if self.cfg.imu.backend == "vqf" else None,
            "stand_still_s": round(f.stand_still_s(), 1),
            "stand_needed_s": self.cfg.imu.idle_bias_min_s,
            # After a swap: idle until the headset lies on its stand ("put it back").
            "awaiting_stand": self._swap_since is not None,
            "swap_picked_up": self._swap_since is not None and self._swap_moved,
            "swap_stand_s": round(self._swap_stand_s, 1) if self._swap_since is not None else None,
            "swap_stand_needed_s": self.swap_stand_needed_s() if self._swap_since is not None else None,
            "swap_timeout_s_left": (round(max(0.0, ic.swap_stand_timeout_s - (now - self._swap_since)))
                                    if self._swap_since is not None else None),
            "motion_dps": None if motion is None else round(motion, 2),
            "spread_dps": None if spread is None else round(spread, 2),
            "put_down_spread_dps": None if quiet is None else round(quiet, 2),
            "stand_floor_dps": None if floor is None else round(floor, 3),
            "stand_floor_s": round(self.floor.learned_s),
            "stand_floor_from": None if floor is None else ("learned" if self.floor.learned else "saved"),
            "stand_floor_needed_s": ic.idle_floor_min_s,
            "dead_still_s": (round(now - self._idle_still_since, 1)
                             if (tracking or self.state == State.IN_HANDS)
                             and self._idle_still_since is not None else None),
            "put_down_after_s": ic.idle_still_s,
            "tilt_deg": None if tilt is None else round(tilt),
            "put_down_tilt_deg": ic.idle_tilt_deg,
            "yaw_deg": round(f.yaw_deg, 1) if tracking else None,
            "pitch_deg": round(f.pitch_deg, 1) if tracking else None,
        }

    def emit_snapshot(self) -> None:
        """Re-send the latest discrete values, so a late-starting TD catches up."""
        self.out.send(f"{self.p}/state", self.state.value)
        self.out.send(f"{self.p}/phase", self.phase.value)
        self._emit_auto_calibrate()
        self._emit_setup()
        self._emit_target()
        self._emit_selected()
