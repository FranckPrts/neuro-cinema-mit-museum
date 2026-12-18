"""Configuration: dataclass defaults, overridden by one or more TOML files.

The dataclass defaults are the source of truth. ``config/installation.toml``
mirrors them with comments so the values can be tuned on site; unknown keys are
rejected so a typo never silently falls back to a default.
"""

from __future__ import annotations

import importlib.util
import math
import re
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, ClassVar

AXIS_NAMES = ("x", "-x", "y", "-y", "z", "-z")


# Selection area layouts inside a column (targets.LAYOUTS): "full" = one
# full-height area (default), "split" = top / bottom by pitch (parked).
AREA_LAYOUTS = ("full", "split")


class ConfigError(ValueError):
    pass


@dataclass
class SourceConfig:
    # "muse_direct" connects to the headset in-process (battery, staff headset swaps);
    # "sim" runs a virtual head (no hardware); "none" runs without a headset.
    kind: str = "muse_direct"


@dataclass
class HeadsetsConfig:
    """In-process headset connection (source.kind = "muse_direct")."""

    # Registered headsets, "LABEL=BLE name", e.g. ["A=Muse-41D2", "B=Muse-0C3A"].
    # The label is the sticker on the headset. Only these are ever connected.
    registry: list[str] = field(default_factory=list)
    # Looking for headsets while none is in use.
    scan_interval_s: float = 10.0
    scan_timeout_s: float = 5.0
    connect_attempts: int = 3
    # After staff choose a headset, it is used only once it moves (they lift it):
    # gyro above this, within the timeout.
    confirm_dps: float = 40.0
    confirm_timeout_s: float = 120.0
    # A lift is motion that lasts: gyro above `confirm_dps` for this long (dips
    # under 0.1 s allowed). The first `confirm_ignore_s` after the link comes up
    # are ignored: the first readings of a fresh link can spike over the
    # threshold (until 0.24.1 one reading confirmed, 0.1 s after the lift step
    # opened, before anyone lifted it).
    confirm_hold_s: float = 0.2
    confirm_ignore_s: float = 0.5
    # In use: no samples this long = lost; then retry the same headset this often.
    stale_after_s: float = 2.0
    reconnect_interval_s: float = 5.0
    # Status: "offline" after this long without a headset in use; "swap soon"
    # below this battery level or estimated time left.
    offline_after_s: float = 60.0
    swap_soon_percent: float = 20.0
    swap_soon_minutes: float = 30.0
    # Fallback when nobody confirms: after this long with no headset, use the
    # only registered headset in range without confirmation. 0 = off.
    auto_adopt_after_s: float = 0.0

    def entries(self) -> list[tuple[str, str]]:
        """(label, BLE name) pairs; raises ConfigError if malformed."""
        out = []
        for item in self.registry:
            label, sep, name = (part.strip() for part in item.partition("="))
            if not sep or not label or not name:
                raise ConfigError(f"headsets.registry: expected 'LABEL=Muse-XXXX', got {item!r}")
            out.append((label, name))
        labels = [label for label, _ in out]
        names = [name for _, name in out]
        if len(set(labels)) != len(labels) or len(set(names)) != len(names):
            raise ConfigError("headsets.registry: labels and names must be unique")
        return out


@dataclass
class HeartRateConfig:
    """Heart rate from the Muse 2 PPG (source.kind = "muse_direct" only).

    `enabled` puts the headset in preset p50, which switches the PPG on and
    adds a 64 Hz optical stream next to the IMU on the Bluetooth link.
    """

    enabled: bool = True
    channel: str = "infrared"  # "ambient", "infrared" or "red"
    window_s: float = 8.0  # each estimate looks at this much signal...
    update_every_s: float = 1.0  # ...and is redone this often
    min_bpm: float = 40.0
    max_bpm: float = 180.0
    # Pulse autocorrelation at the beat period (0..1) needed to trust an estimate.
    # Noise alone rarely reaches 0.65 (synthetic tests); tune on real recordings.
    min_quality: float = 0.7
    # Head moving (gyro range above this): pause estimates for one window.
    motion_dps: float = 15.0
    # Keep reporting the last good estimate this long, then report unknown.
    hold_s: float = 15.0
    # bpm sent on /heart while unknown (never -1): a plausible resting rate.
    # age_s = -1 (and quality 0) is what marks it as a placeholder.
    unknown_bpm: float = 60.0


@dataclass
class EegBandsConfig:
    """Band edges in Hz, [lo, hi): lower edge included, upper excluded. The five
    names are fixed (they are OSC addresses); only the edges can move. They must
    follow each other without overlap."""

    delta: list[float] = field(default_factory=lambda: [1.0, 4.0])
    theta: list[float] = field(default_factory=lambda: [4.0, 8.0])
    alpha: list[float] = field(default_factory=lambda: [8.0, 13.0])
    beta: list[float] = field(default_factory=lambda: [13.0, 30.0])
    gamma: list[float] = field(default_factory=lambda: [30.0, 44.0])

    def table(self) -> tuple[tuple[str, float, float], ...]:
        return tuple((f.name, *getattr(self, f.name)) for f in fields(self))


@dataclass
class EegQualityConfig:
    """Signal-quality verdict per electrode, the BrainWaves method
    (github.com/makebrainwaves/BrainWaves @ 2085710, src/renderer/utils/eeg/pipes.ts):
    the median of the band-passed signal's standard deviation over `epoch_s`
    epochs in the last `window_s`, classed by these thresholds, with hysteresis.
    One set for every headset: all are Muse 2s with the same amplifier."""

    epoch_s: float = 0.25
    window_s: float = 3.0
    off_below_uv: float = 1.5  # pooled SD below this: 0 off (flat, not touching skin)
    ok_from_uv: float = 15.0  # at or above: 2 ok (else 3 good)
    bad_from_uv: float = 22.5  # at or above: 1 bad (noisy)
    worsen_s: float = 0.5  # a worse class must hold this long before it is reported...
    improve_s: float = 1.0  # ...a better one this long; to or from off at once


@dataclass
class EegBlinkConfig:
    """Blink detector on AF7 + AF8, ported from BrainWaves
    (src/renderer/utils/eeg/exploreSignal.ts, ExploreSession.detect): an
    MNE-style 1-10 Hz EOG heuristic, not a validated classifier. Shown on
    the /eeg page only (/nc/eeg/blink removed in 0.22.0); not wired to any gesture."""

    enabled: bool = True
    learn_s: float = 2.0  # thresholds and the quiet test look at this much signal
    warmup_s: float = 3.0  # data needed after a reset before thresholds are learned
    blink_sd_factor: float = 6.0  # threshold = max(this x SD of the 1-10 Hz trace,
    raw_sd_factor: float = 3.0  # ...this x SD of the raw signal)
    quiet_muscle_ratio: float = 0.35  # quiet: muscle (>20 Hz) variance below this x raw variance
    unstable_after_s: float = 0.75  # not quiet this long: stop detecting
    end_threshold_ratio: float = 0.4  # a blink ends below max(this x threshold,
    end_peak_ratio: float = 0.2  # ...this x its peak)
    min_s: float = 0.1  # accepted durations
    max_s: float = 0.4
    min_correlation: float = 0.8  # AF7/AF8 1-10 Hz similarity during the blink
    max_peak_ratio: float = 3.0  # AF7/AF8 peaks within this ratio (and its inverse)
    max_muscle_ratio: float = 0.3  # muscle energy below this x blink energy
    # Not in BrainWaves: raw peak-to-peak at least this x the larger threshold (0 = their rule).
    min_amplitude_ratio: float = 1.0
    refractory_s: float = 0.25


@dataclass
class EegConfig:
    """EEG from the Muse 2 (source.kind = "muse_direct" only).

    `enabled` subscribes to the four electrodes for the whole connection: about
    107 more Bluetooth notifications a second next to the IMU (35) and PPG (32).
    The engine sends the electrodes' signal, a quality verdict per electrode
    and the head-average band powers on /nc/eeg/* while a headset is in use,
    and shows them, per-electrode bands and blinks on the /eeg staff page. Nothing is written to disk. One set of values
    for every headset: differences come from the wearer, not the unit.
    """

    enabled: bool = True
    aux: bool = False  # also send the right AUX input (/nc/eeg/aux), if the preset carries it
    send_raw: bool = True  # send each electrode's signal (/nc/eeg/tp9 ...), at 256 / raw_decimate Hz
    raw_filter: str = "bandpass"  # "bandpass" (band_lo_hz..band_hi_hz) or "none" (true raw, ~800 uV offset)
    band_lo_hz: float = 1.0
    band_hi_hz: float = 45.0
    # Signal rate on OSC: 4 = 64 Hz (behind a 28 Hz low-pass), 2 = 128 Hz, 1 = 256 Hz.
    # TouchDesigner only draws it; quality, spectrum and blinks always use 256 Hz.
    raw_decimate: int = 4
    psd_window_s: float = 2.0  # Welch segment (0.5 Hz bins at 2 s)...
    psd_span_s: float = 4.0  # ...over this much signal...
    update_hz: float = 4.0  # ...redone and sent (quality, bands) this often
    # Up to this many EEG chunks (12 samples, 47 ms each) lost in a row are bridged
    # in the spectrum with a straight line, so spectrum and bands keep flowing on a
    # lossy link; more (or over 1 s without EEG) restarts the spectrum. 0 = never bridge.
    max_fill_chunks: int = 3
    plot_window_s: float = 3.0  # /eeg page sweep length
    line_hz: float = 60.0  # mains frequency: notched out of the signal, marked on the /eeg spectrum
    motion_dps: float = 15.0  # head turning faster than this: `moving` = 1 on /nc/eeg/status
    bands: EegBandsConfig = field(default_factory=EegBandsConfig)
    quality: EegQualityConfig = field(default_factory=EegQualityConfig)
    blink: EegBlinkConfig = field(default_factory=EegBlinkConfig)


@dataclass
class StatusPageConfig:
    # Local web page for staff: engine state and buttons (calibrate, headset put
    # down, re-centre), plus headsets and battery with source.kind =
    # "muse_direct". host "0.0.0.0" makes it reachable from a tablet on the
    # same network.
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8081  # 8080 is the 3D viewer


@dataclass
class NotifyMessagesConfig:
    # Which staff alerts this machine sends (false = never). One switch per
    # message in notify.MESSAGES, where their text, priority and tags live;
    # the README's "Staff alerts (ntfy)" table lists them all.
    swap_soon: bool = True
    offline: bool = True
    all_good: bool = True
    engine_started: bool = True
    engine_restarted: bool = True
    engine_stopped: bool = True
    engine_error: bool = True
    test: bool = True


@dataclass
class NotifyConfig:
    # Phone / desktop alerts for staff through ntfy (https://ntfy.sh): swap
    # soon, offline, engine started / restarted after a crash / stopped, and a
    # test message from the status page. Off by default; put the server and
    # topic (and any token) in config/local.toml.
    enabled: bool = False
    server: str = "https://ntfy.sh"  # or a self-hosted ntfy, e.g. "http://192.168.1.20:2586"
    topic: str = ""  # long and hard to guess on ntfy.sh: anyone who knows it can read it
    token: str = ""  # access token for a protected server (local.toml only, never committed)
    title: str = "NeuroCinema"  # notification title prefix
    status_url: str = ""  # e.g. "http://neurocinema.local:8081": tapping a notification opens it
    timeout_s: float = 5.0  # one HTTP request
    retry_for_s: float = 600.0  # keep retrying a failed message this long, then drop it
    messages: NotifyMessagesConfig = field(default_factory=NotifyMessagesConfig)


@dataclass
class ImuConfig:
    # Orientation backend: "vqf" (https://vqf.readthedocs.io) or
    # "complementary" (the filter below, the default until 2026-11-10). VQF
    # only replaces how "up" and the gyro bias are estimated; yaw and
    # targets are shared.
    backend: str = "vqf"
    # Sensor axis pointing out of the forehead. Verify on the real headset.
    forward_axis: str = "x"
    invert_yaw: bool = False
    invert_pitch: bool = False
    # Complementary filter on gravity: larger = trust the gyro longer.
    gravity_tau_s: float = 1.0
    # Accelerometer only corrects gravity when |acc| is within 1 g +/- this.
    acc_trust_band_g: float = 0.15
    # Stillness: over `still_window_s`, every gyro axis varies by less than
    # `still_gyro_range_dps` and |acc| by less than `still_acc_range_g`.
    still_window_s: float = 0.5
    still_gyro_range_dps: float = 3.0
    still_acc_range_g: float = 0.03
    # Window of the gyro standard deviation the "put down" check uses
    # (interaction.idle_gyro_std_dps).
    spread_window_s: float = 2.0
    # Gyro bias keeps being re-estimated while still, unless the mean rate is
    # further than this from the current bias (that is a slow turn, not bias).
    bias_tau_s: float = 8.0
    bias_update_max_dps: float = 2.0
    max_bias_dps: float = 20.0
    # While still, stop integrating yaw (zero-velocity update).
    freeze_yaw_when_still: bool = True
    # Gyro bias learned while the headset lies still off the head (engine idle):
    # a running mean over `idle_bias_tau_s`, usable after `idle_bias_min_s` of
    # stillness. Calibration uses it instead of the 2 s worn mean if it is
    # younger than `idle_bias_max_age_s` (0 = off) and within
    # `bias_update_max_dps` of that mean. Kept across a dropout of the same headset.
    idle_bias_tau_s: float = 10.0
    idle_bias_min_s: float = 5.0
    idle_bias_max_age_s: float = 600.0
    # VQF only (https://vqf.readthedocs.io, VQFParams): accelerometer low-pass
    # time constant; rest detection thresholds and minimum duration; the
    # largest gyro bias it can represent (above it, rest is never detected).
    vqf_tau_acc_s: float = 3.0
    vqf_rest_th_gyr_dps: float = 4.0
    vqf_rest_th_acc_ms2: float = 1.0
    vqf_rest_min_s: float = 1.0
    # EXPERIMENTAL (2026-12-17): while gyro z is clipped at 245 deg/s, estimate
    # the real yaw rate from the centripetal acceleration on accelerometer y
    # (dev_y = declip_k_g * w^2, w in rad/s; 0.0099 = lever arm ~10 cm, fitted
    # on headset F). Off by default.
    declip_accel: bool = False
    declip_k_g: float = 0.0099
    # Muse gyros: up to ~6.5 deg/s on one axis measured on headset C (2026-11-09);
    # the sensor's own spec allows +/-10 deg/s.
    vqf_bias_clip_dps: float = 10.0
    # Gyro bias with VQF: "vqf" (its own estimate, learned at rest and during
    # motion; calibration keeps it under the idle-bias rules above and if its
    # uncertainty is below `vqf_bias_max_sigma_dps`, otherwise starts from the
    # worn mean) or "stillness" (the idle / calibration / still-update bias above).
    vqf_bias_from: str = "vqf"
    vqf_bias_max_sigma_dps: float = 0.1


@dataclass
class CalibrationConfig:
    # Continuous stillness needed, looking at the middle of the middle screen.
    still_s: float = 2.0
    # After this long without success, send a `calibration_slow` event once.
    slow_after_s: float = 15.0


@dataclass
class TargetsConfig:
    # true: the screens' yaws (centres and edges) come from the room file, so
    # the engine, the viewer and the camera bench share one room. false: use
    # the three *_yaw_deg keys below (column boundaries halfway between them).
    from_room: bool = True
    # Which room: a file name in config/rooms/ without .toml ("onx",
    # "mit-museum"). Read at startup; restart the engine to change rooms.
    room: str = "onx"
    # Explicit room file instead of `room` (empty = config/rooms/<room>.toml).
    # Relative paths are tried from the current folder, then the repo root.
    room_file: str = ""
    # Yaw of each screen's centre, degrees, + = visitor's right. Filled from
    # the room file when from_room is true (setting them then is an error).
    left_yaw_deg: float = -40.0
    middle_yaw_deg: float = 0.0
    right_yaw_deg: float = 40.0
    # Width of the dead band around each column boundary.
    yaw_hysteresis_deg: float = 6.0
    # from_room = false only: beyond the outer screens' centres by more than
    # this = no target. With the room, no target = past the side screens' ends.
    outer_margin_deg: float = 30.0
    # Selection areas inside each column: "full" (one full-height area, the
    # default) or "split" (top / bottom halves by pitch, parked). A selection
    # setup may set its own `areas`.
    areas: str = "full"
    # Pitch of the horizontal divider relative to the calibration gaze
    # (with areas = "full": the centre of the pitch band that counts).
    split_pitch_deg: float = 0.0
    # Width of the dead band around the divider (and the band's outer ends).
    pitch_hysteresis_deg: float = 4.0
    # Further than this above/below split_pitch_deg = no target.
    max_pitch_deg: float = 40.0
    # Selection setup active at startup: a name from setups_file, or the
    # built-in one ("room" with from_room, else "manual"), which uses the
    # bounds above. Empty = the room file's [selection] setup, else the
    # built-in one. Switchable at runtime with /<prefix>/cmd/setup <name>.
    setup: str = ""
    # Named selection setups (yaw range of each column). Relative: current
    # folder, then the repo root.
    setups_file: str = "config/selection_setups.toml"

    # Set by load_config from the room (not a config key): (left outer end,
    # left|middle, middle|right, right outer end), degrees.
    column_bounds: ClassVar[tuple[float, float, float, float] | None] = None
    room_hash: ClassVar[str] = ""  # first 12 hex digits of the room file's SHA-1

    def bounds(self) -> tuple[float, float, float, float]:
        if self.column_bounds is not None:
            return self.column_bounds
        m = self.outer_margin_deg
        return (self.left_yaw_deg - m, (self.left_yaw_deg + self.middle_yaw_deg) / 2,
                (self.middle_yaw_deg + self.right_yaw_deg) / 2, self.right_yaw_deg + m)


@dataclass
class OscillationConfig:
    """A head gesture: alternating lobes of angular velocity on one axis
    (gestures.py)."""

    enter_dps: float = 30.0
    exit_dps: float = 12.0
    peak_dps: float = 60.0
    min_lobes: int = 2
    max_gap_s: float = 0.35
    max_lobe_s: float = 0.6
    # Primary-axis motion must exceed the other axis by this factor.
    dominance: float = 1.5
    cooldown_s: float = 0.8
    # Direction the first lobe must have: -1 negative, 1 positive, 0 either.
    first_sign: int = 0


@dataclass
class ShakeConfig(OscillationConfig):
    """Head shake = re-centre (as /cmd/reset), while tracking (ACTIVE).

    Off by default; `recentre` is the setting at startup, and the status page
    and /cmd/shake_recentre 0|1 switch it while running. A shake (yaw rate
    swinging left/right `min_lobes` times) zeroes yaw once the head has been
    still for `settle_s` (it faces the middle screen again), or after
    `timeout_s` at the latest. No state change: the engine stays ACTIVE; the
    target drops (-1) at the shake and comes back after the re-centre. There
    is no nod: the engine does not select (TouchDesigner does)."""

    enter_dps: float = 35.0
    exit_dps: float = 15.0
    peak_dps: float = 70.0
    min_lobes: int = 3
    recentre: bool = False
    settle_s: float = 0.3
    timeout_s: float = 3.0


@dataclass
class InteractionConfig:
    # /progress/dwell reaches 1.0 after facing the target this long.
    min_dwell_s: float = 1.0
    # IDLE (headset not worn, interaction over): as quiet as a stand for
    # `idle_still_s`. Optionally also when tilted more than `idle_tilt_deg`
    # from the calibration pose for `idle_tilt_s` (0 = off, the default: a
    # headset left in an odd position made it brittle).
    # "As quiet as a stand": the gyro's largest per-axis standard deviation over
    # `imu.spread_window_s` below `idle_floor_factor` x this headset's own
    # noise floor (learned while idle and still on the stand, at least
    # `idle_floor_min_s` of it), and never above `idle_gyro_std_max_dps`.
    # Until a floor is learned (or loaded from `stand_noise_file`) a session
    # does not end by itself. A worn headset
    # stays above 2x its floor (bench/imu: 0.57 vs 0.27 on one Muse, 0.31 vs
    # 0.08 on another; with a 0.27 floor the 0.45 cap, not the factor, keeps
    # the line below that head). 0 for the cap turns the rule off.
    idle_still_s: float = 10.0
    idle_floor_factor: float = 1.8  # 1.6 until 0.17.3 (missed a put-down, bench/eeg stand check S01), 2.0 until 0.19.1
    idle_floor_min_s: float = 10.0
    idle_gyro_std_max_dps: float = 0.45
    # Where each headset's stand noise is kept across engine starts (JSON, by
    # Bluetooth name; relative to the repo root). "" = learned afresh each run.
    stand_noise_file: str = "run/stand-noise.json"
    idle_tilt_deg: float = 0.0
    idle_tilt_s: float = 3.0
    # Leaving IDLE: any gyro reading above this means the headset was picked
    # up (IN_HANDS; CALIBRATING with auto_calibrate).
    wake_dps: float = 30.0
    # The calibration mode at startup (the status page and /cmd/auto_calibrate
    # switch it while running). false: calibration starts only on
    # /cmd/recalibrate (or /cmd/start) from TouchDesigner, since visitors pass
    # the headset on between chapters. true, for running without TouchDesigner:
    # IN_HANDS goes straight on to calibrating (picking it up, a mid-session
    # reconnect, a handover); such a calibration on the stand goes back to IDLE.
    auto_calibrate: bool = False
    # After a headset swap (staff chose one on the status page and lifted it,
    # the same letter as before included; or a new headset id), IDLE ignores
    # motion until the headset has lain still on its stand for `swap_stand_s`
    # (at least `imu.idle_bias_min_s`; `idle_floor_min_s` while its stand noise
    # is unknown), so the first visitor calibrates with the bias and stand
    # noise learned there, not on the staff member's hand. A reconnect after a
    # dropout is not a swap. Woken anyway after `swap_stand_timeout_s`, for a
    # headset handed straight to a visitor. 0 = off.
    swap_stand_s: float = 5.0
    swap_stand_timeout_s: float = 20.0
    start_phase: str = "choosing"


@dataclass
class OscConfig:
    prefix: str = "/nc"
    # Every message goes to each destination ("host:port"). Add the monitor
    # here (e.g. "127.0.0.1:7002") to watch alongside TouchDesigner.
    destinations: list[str] = field(default_factory=lambda: ["127.0.0.1:7000"])
    listen_host: str = "127.0.0.1"
    listen_port: int = 7001
    pose_rate_hz: float = 30.0
    status_rate_hz: float = 2.0
    snapshot_rate_hz: float = 1.0
    # false (default): EEG and /heart stream whatever /worn says; receivers
    # gate on /worn (on the stand the signal and bands are noise). When /worn
    # goes to -1 (no data) the signal sends 0.0 once; bands go on as 0, /heart as unknown_bpm (age_s -1).
    # true: while /worn is 0 (on its stand) or -1 (no data), raw EEG sends 0.0
    # once per address, EEG bands 0 once and /heart unknown_bpm (age_s -1) once, then all of them
    # stop until the headset is worn or in hands again.
    mute_when_not_worn: bool = False
    # Parked in 0.22.0: /status, /eeg/status and /headset (input health,
    # EEG link, headset battery) no longer stream; the status page shows them.
    # true streams them again, 2 Hz (status_rate_hz).
    send_status: bool = False


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: str = "logs/neurocinema.log"


@dataclass
class Config:
    source: SourceConfig = field(default_factory=SourceConfig)
    headsets: HeadsetsConfig = field(default_factory=HeadsetsConfig)
    status_page: StatusPageConfig = field(default_factory=StatusPageConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    heart_rate: HeartRateConfig = field(default_factory=HeartRateConfig)
    eeg: EegConfig = field(default_factory=EegConfig)
    imu: ImuConfig = field(default_factory=ImuConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    targets: TargetsConfig = field(default_factory=TargetsConfig)
    interaction: InteractionConfig = field(default_factory=InteractionConfig)
    shake: ShakeConfig = field(default_factory=ShakeConfig)
    osc: OscConfig = field(default_factory=OscConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> None:
        if self.source.kind == "muse":
            raise ConfigError("source.kind 'muse' (headset via muselsl + LSL) was removed; "
                              "use 'muse_direct' with headsets.registry")
        if self.source.kind not in ("muse_direct", "sim", "none"):
            raise ConfigError(
                f"source.kind must be 'muse_direct', 'sim' or 'none', got {self.source.kind!r}")
        self.headsets.entries()
        if self.headsets.connect_attempts < 1:
            raise ConfigError("headsets.connect_attempts must be at least 1")
        hr = self.heart_rate
        if hr.channel not in ("ambient", "infrared", "red"):
            raise ConfigError("heart_rate.channel must be 'ambient', 'infrared' or 'red'")
        if not 0 < hr.min_bpm < hr.max_bpm:
            raise ConfigError("heart_rate: expected 0 < min_bpm < max_bpm")
        if not (math.isfinite(hr.unknown_bpm) and hr.unknown_bpm >= 0):
            raise ConfigError("heart_rate.unknown_bpm must be 0 or more (it is sent in place of -1)")
        if hr.window_s < 60.0 / hr.min_bpm * 2 or hr.update_every_s <= 0:
            raise ConfigError("heart_rate.window_s must cover at least two beats at min_bpm; "
                              "update_every_s must be positive")
        eeg = self.eeg
        nyquist = 256.0 / 2
        if eeg.raw_filter not in ("bandpass", "none"):
            raise ConfigError("eeg.raw_filter must be 'bandpass' or 'none'")
        if not 0 < eeg.band_lo_hz < eeg.band_hi_hz < nyquist:
            raise ConfigError(f"eeg: expected 0 < band_lo_hz < band_hi_hz < {nyquist:g}")
        if eeg.raw_decimate not in (1, 2, 4):
            raise ConfigError("eeg.raw_decimate must be 1, 2 or 4")
        if not 0.5 <= eeg.psd_window_s <= eeg.psd_span_s:
            raise ConfigError("eeg: expected 0.5 <= psd_window_s <= psd_span_s")
        if not 0 < eeg.update_hz <= 20:
            raise ConfigError("eeg.update_hz must be between 0 and 20")
        if not 0 <= eeg.max_fill_chunks <= 10:
            raise ConfigError("eeg.max_fill_chunks must be between 0 and 10")
        if eeg.plot_window_s <= 0 or eeg.plot_window_s > 30:
            raise ConfigError("eeg.plot_window_s must be between 0 and 30")
        if eeg.line_hz not in (50.0, 60.0):
            raise ConfigError("eeg.line_hz must be 50 or 60 (mains frequency)")
        edges = eeg.bands.table()
        prev_hi = 0.0
        for name, *edge in edges:
            if len(edge) != 2 or not prev_hi <= edge[0] < edge[1] < nyquist:
                raise ConfigError(f"eeg.bands.{name}: expected [lo, hi], in order, after the previous band "
                                  f"and below {nyquist:g} Hz")
            prev_hi = edge[1]
        q = eeg.quality
        if not 0 < q.epoch_s <= q.window_s:
            raise ConfigError("eeg.quality: expected 0 < epoch_s <= window_s")
        if not 0 <= q.off_below_uv < q.ok_from_uv < q.bad_from_uv:
            raise ConfigError("eeg.quality: expected off_below_uv < ok_from_uv < bad_from_uv")
        if q.worsen_s < 0 or q.improve_s < 0:
            raise ConfigError("eeg.quality: worsen_s and improve_s must not be negative")
        b = eeg.blink
        if not 0 < b.min_s < b.max_s:
            raise ConfigError("eeg.blink: expected 0 < min_s < max_s")
        if b.learn_s <= 0 or b.warmup_s < b.learn_s:
            raise ConfigError("eeg.blink: expected 0 < learn_s <= warmup_s")
        if b.max_peak_ratio < 1 or not 0 < b.min_correlation <= 1:
            raise ConfigError("eeg.blink: expected max_peak_ratio >= 1 and 0 < min_correlation <= 1")
        if self.imu.forward_axis not in AXIS_NAMES:
            raise ConfigError(f"imu.forward_axis must be one of {AXIS_NAMES}")
        if self.imu.backend not in ("complementary", "vqf"):
            raise ConfigError(f"imu.backend must be 'complementary' or 'vqf', got {self.imu.backend!r}")
        if self.imu.vqf_bias_from not in ("vqf", "stillness"):
            raise ConfigError("imu.vqf_bias_from must be 'vqf' or 'stillness'")
        if self.imu.backend == "vqf" and importlib.util.find_spec("vqf") is None:
            raise ConfigError("imu.backend = 'vqf' needs the vqf package: pip install -e . "
                              "(or set imu.backend = 'complementary')")
        t = self.targets
        if not t.left_yaw_deg < t.middle_yaw_deg < t.right_yaw_deg:
            raise ConfigError("targets: expected left_yaw_deg < middle_yaw_deg < right_yaw_deg")
        if self.targets.areas not in AREA_LAYOUTS:
            raise ConfigError(f"targets.areas must be one of {', '.join(AREA_LAYOUTS)}, "
                              f"got {self.targets.areas!r}")
        if self.interaction.start_phase not in ("choosing", "watching"):
            raise ConfigError("interaction.start_phase must be 'choosing' or 'watching'")
        if self.interaction.min_dwell_s <= 0:
            raise ConfigError("interaction.min_dwell_s must be positive")
        sh = self.shake
        if sh.settle_s < 0 or sh.timeout_s <= 0:
            raise ConfigError("shake.settle_s must be >= 0 and shake.timeout_s positive")
        if sh.min_lobes < 2 or not 0 < sh.exit_dps <= sh.enter_dps <= sh.peak_dps:
            raise ConfigError("shake: needs min_lobes >= 2 and 0 < exit_dps <= enter_dps <= peak_dps")
        for dest in self.osc.destinations:
            parse_host_port(dest)
        if not self.osc.prefix.startswith("/"):
            raise ConfigError("osc.prefix must start with '/'")
        n = self.notify
        if n.enabled:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", n.topic):
                raise ConfigError("notify.topic: 1 to 64 letters, digits, '-' or '_' (pick a long, "
                                  "hard-to-guess one on ntfy.sh)")
            if not n.server.startswith(("http://", "https://")):
                raise ConfigError(f"notify.server must start with http:// or https://, got {n.server!r}")
        if n.timeout_s <= 0:
            raise ConfigError("notify.timeout_s must be positive")
        if n.retry_for_s < 0:
            raise ConfigError("notify.retry_for_s must not be negative")


def parse_host_port(value: str) -> tuple[str, int]:
    host, sep, port = value.rpartition(":")
    if not sep or not host or not port.isdigit():
        raise ConfigError(f"expected 'host:port', got {value!r}")
    return host, int(port)


def _coerce(current: Any, value: Any, name: str) -> Any:
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"{name}: expected true/false, got {value!r}")
        return value
    if isinstance(current, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{name}: expected a number, got {value!r}")
        return float(value)
    if isinstance(current, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{name}: expected an integer, got {value!r}")
        return value
    if isinstance(current, str):
        if not isinstance(value, str):
            raise ConfigError(f"{name}: expected a string, got {value!r}")
        return value
    if isinstance(current, list) and current and all(isinstance(v, float) for v in current):
        if not isinstance(value, list) or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                  for v in value):
            raise ConfigError(f"{name}: expected a list of numbers, got {value!r}")
        return [float(v) for v in value]
    if isinstance(current, list):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ConfigError(f"{name}: expected a list of strings, got {value!r}")
        return list(value)
    raise ConfigError(f"{name}: unsupported setting type")


# Keys that existed once: a clearer error than "unknown" for an old local.toml.
_REMOVED_KEYS = {
    "muse": "the [muse] section belonged to the muselsl + LSL source, which was removed; "
            "headsets are set in [headsets] registry (source.kind = 'muse_direct')",
    "interaction.selected_hold_s": "the selected state is gone, and since 0.16.0 the engine "
                                   "does not select at all (TouchDesigner does)",
    "gestures": "nods were removed in 0.16.0: the engine does not select (TouchDesigner "
                "does, from /state/target and /progress/dwell); a shake that re-centres is back "
                "in 0.24.0 as the [shake] section (recentre = true)",
    "interaction.nod_cooldown_s": "nods were removed in 0.16.0 (the engine does not select)",
    "interaction.reanchor_gain": "selections were removed in 0.16.0, and with them the yaw pull "
                                 "towards the selected screen",
    "interaction.reset_settle_s": "the resetting state was removed in 0.16.0; a shake's settle "
                                  "time is shake.settle_s (0.24.0)",
    "interaction.reset_timeout_s": "the resetting state was removed in 0.16.0; a shake's settle "
                                   "timeout is shake.timeout_s (0.24.0)",
    "camera": "the camera relay (/nc/cam/*, port 7004) was removed in 0.22.0; delete the [camera] section",
}


def _merge(obj: Any, data: dict[str, Any], path: str) -> None:
    known = {f.name for f in fields(obj)}
    for key, value in data.items():
        name = f"{path}{key}"
        if name in _REMOVED_KEYS:
            raise ConfigError(f"'{name}' was removed: {_REMOVED_KEYS[name]}")
        if key not in known:
            raise ConfigError(f"unknown config key '{name}'")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ConfigError(f"{name}: expected a [{name}] table")
            _merge(current, value, f"{name}.")
        else:
            setattr(obj, key, _coerce(current, value, name))


_YAW_KEYS = ("left_yaw_deg", "middle_yaw_deg", "right_yaw_deg")
_REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(paths: list[Path] | tuple[Path, ...] = (), apply_room: bool = True) -> Config:
    """Defaults, then each file in order (later files win), then the screen
    yaws from the room file when targets.from_room is true."""
    cfg = Config()
    yaw_set_in: Path | None = None
    for path in paths:
        with open(path, "rb") as f:
            try:
                data = tomllib.load(f)
            except tomllib.TOMLDecodeError as e:
                raise ConfigError(f"{path}: {e}") from e
        if any(k in data.get("targets", {}) for k in _YAW_KEYS):
            yaw_set_in = Path(path)
        try:
            _merge(cfg, data, "")
        except ConfigError as e:
            raise ConfigError(f"{path}: {e}") from e
    if apply_room and cfg.targets.from_room:
        if yaw_set_in is not None:
            raise ConfigError(f"{yaw_set_in}: targets.*_yaw_deg are set but targets.from_room = true "
                              "(the room file gives them); set from_room = false to use them")
        apply_room_file(cfg.targets)
    cfg.validate()
    return cfg


def repo_path(name: str) -> Path:
    """A file the engine writes: as given if absolute, else under the repo root."""
    path = Path(name)
    return path if path.is_absolute() else _REPO_ROOT / path


def resolve_path(name: str) -> Path:
    """A config-relative file: as given (current folder), else from the repo root."""
    path = Path(name)
    if not path.is_absolute() and not path.exists():
        path = _REPO_ROOT / path
    return path


ROOMS_DIR = "config/rooms"


def room_path(t: TargetsConfig) -> Path:
    """The room file `t` selects: targets.room_file if set, else config/rooms/<room>.toml."""
    if t.room_file:
        path = resolve_path(t.room_file)
        if not path.exists():
            raise ConfigError(f"targets.room_file: {t.room_file} not found (or set targets.from_room = false)")
        return path
    path = resolve_path(f"{ROOMS_DIR}/{t.room}.toml")
    if not path.exists():
        names = sorted(f.stem for f in resolve_path(ROOMS_DIR).glob("*.toml"))
        raise ConfigError(f"targets.room: no room '{t.room}' in {ROOMS_DIR}/ (known: {', '.join(names) or 'none'})")
    return path


def apply_room_file(t: TargetsConfig) -> None:
    """Screen centres and edges from the room file, into `t`."""
    from .room import RoomError, load_room, screen_layout

    path = room_path(t)
    import hashlib

    try:
        room = load_room(path)
        layout = screen_layout(room)
    except RoomError as e:
        raise ConfigError(f"targets.room_file: {e}") from e
    if not t.setup:  # the room's own default; targets.setup / --setup win
        t.setup = room["selection"]["setup"]
    t.left_yaw_deg = layout.centre["left"]
    t.middle_yaw_deg = layout.centre["middle"]
    t.right_yaw_deg = layout.centre["right"]
    t.column_bounds = layout.bounds
    t.room_hash = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
