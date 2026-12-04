"""`nc-engine`: run the head-gesture engine."""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .app import App
from .config import Config, ConfigError, load_config, repo_path
from .logthrottle import LogThrottle
from .notify import Notifier
from .osc import OscCommandServer, OscOutput
from .setups import load_setups, startup_name

log = logging.getLogger("neurocinema")

DEFAULT_CONFIG = Path("config/installation.toml")
LOCAL_CONFIG = Path("config/local.toml")
# Creating this file stops the engine cleanly (checked once a second). Windows
# has no SIGTERM for console programs: scripts/nc-cleanup.ps1 uses it, so the
# stop is not reported as a crash at the next start.
STOP_FILE = "run/engine.stop"


def stop_file_hook(path: Path, stop: Callable[[], None]) -> Callable[[float], None]:
    """An App hook: calls `stop` once `path` exists (and deletes it)."""
    next_check = [0.0]

    def tick(_now: float) -> None:
        mono = time.monotonic()  # the source's clock may not be wall time
        if mono < next_check[0]:
            return
        next_check[0] = mono + 1.0
        try:
            if path.exists():
                path.unlink()
                log.info("stop requested (%s)", path.name)
                stop()
        except OSError as e:
            log.warning("cannot read or delete %s: %s", path, e)

    return tick


def setup_logging(cfg: Config, level_override: str | None) -> None:
    level = getattr(logging, (level_override or cfg.logging.level).upper(), logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(level)
    throttle = LogThrottle()  # a fault repeating for hours must not push the history out
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    console.addFilter(throttle)
    root.addHandler(console)
    if cfg.logging.file:
        path = Path(cfg.logging.file)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.handlers.RotatingFileHandler(path, maxBytes=2_000_000, backupCount=5)
            fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
            fh.addFilter(throttle)
            root.addHandler(fh)
        except OSError as e:
            log.warning("cannot write log file %s: %s", path, e)


# Starting battery of the simulated headsets (--sim-headsets). A starts low so
# the "swap soon" state shows up within a few minutes.
SIM_BATTERY = {"A": 22.0, "B": 96.0, "C": 71.0, "D": 100.0}


def make_headset_manager(cfg: Config, simulated: bool, keyboard: bool = False):
    from .ble import BleWorker
    from .headsets import HeadsetManager

    if simulated:
        from .ble import FakeDriver

        # With the keyboard, staff "pick up" the chosen headset with `o`; without
        # it, the fake headset lifts itself 3 s after connecting.
        driver = FakeDriver({f"Muse-SIM{label}": pct for label, pct in SIM_BATTERY.items()},
                            lifted_after_s=None if keyboard else 3.0)
    else:
        if not cfg.headsets.registry:
            log.error("source.kind = 'muse_direct' needs headsets.registry, e.g. "
                      "registry = [\"A=Muse-41D2\"] in config/local.toml (names from `muselsl list`)")
            return None
        try:
            from .ble import MuselslDriver

            driver = MuselslDriver()
        except ImportError as e:
            log.error("headset support is not installed (%s); run: pip install -e '.[muse]'", e)
            return None
    log.info("headsets: %s", ", ".join(cfg.headsets.registry))
    if cfg.heart_rate.enabled:
        log.info("headset PPG on (preset p50); heart rate on %s/heart", cfg.osc.prefix)
    if cfg.eeg.enabled:
        log.info("headset EEG on; signal, quality, bands and blinks on %s/eeg/*, page /eeg", cfg.osc.prefix)
    return HeadsetManager(cfg.headsets, BleWorker(driver, ppg=cfg.heart_rate.enabled, eeg=cfg.eeg.enabled))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="nc-engine", description=__doc__)
    p.add_argument("-c", "--config", type=Path, action="append",
                   help=f"TOML config file (repeatable; default {DEFAULT_CONFIG} then {LOCAL_CONFIG} if present)")
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--sim", action="store_true", help="use the virtual head instead of the headset")
    kind.add_argument("--no-headset", action="store_true",
                      help="run without a headset (source.kind = none): only relay the camera")
    p.add_argument("--no-camera", action="store_true", help="do not listen for the camera bench")
    p.add_argument("--no-keyboard", action="store_true",
                   help="simulator (--sim, --sim-headsets) without keyboard control")
    p.add_argument("--unmanaged", action="store_true",
                   help="do not launch muselsl; read LSL streams published by something else")
    kind.add_argument("--sim-headsets", action="store_true",
                      help="in-process headset manager with four simulated headsets, as in the museum: "
                           "choose one on the status page, then drive it from the keyboard")
    p.add_argument("--setup", metavar="NAME",
                   help="selection setup to start with (overrides targets.setup; names in "
                        "config/selection_setups.toml, or the built-in 'room' / 'manual')")
    p.add_argument("--log-level", help="DEBUG, INFO, WARNING ...")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = args.config or [p for p in (DEFAULT_CONFIG, LOCAL_CONFIG) if p.exists()]
    try:
        cfg = load_config(paths)
        if args.setup is not None:
            cfg.targets.setup = args.setup
        setups = load_setups(cfg.targets)
        startup_name(cfg.targets, setups)
    except (ConfigError, OSError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if args.sim:
        cfg.source.kind = "sim"
    if args.no_headset:
        cfg.source.kind = "none"
    if args.no_camera:
        cfg.camera.enabled = False
    if args.unmanaged:
        cfg.muse.manage_stream = False
    if args.sim_headsets:
        cfg.source.kind = "muse_direct"
        cfg.headsets.registry = [f"{label}=Muse-SIM{label}" for label in SIM_BATTERY]
    setup_logging(cfg, args.log_level)
    log.info("config: %s", ", ".join(map(str, paths)) or "built-in defaults")
    if cfg.eeg.enabled and cfg.source.kind != "muse_direct":
        log.info("no EEG this run: eeg.enabled needs source.kind = 'muse_direct' (or --sim-headsets), "
                 "not %r", cfg.source.kind)
    t = cfg.targets
    if t.from_room:
        log.info("room: %s (%s), screen centres %.1f / %.1f / %.1f deg", t.room_file or t.room,
                 t.room_hash, t.left_yaw_deg, t.middle_yaw_deg, t.right_yaw_deg)

    from .oscwatch import CAM, CMD, OUT, OscWatch

    watch = OscWatch(cfg.osc.prefix, {
        OUT: "→ " + ", ".join(cfg.osc.destinations),
        CMD: f"← {cfg.osc.listen_host}:{cfg.osc.listen_port}",
        CAM: f"← {cfg.camera.listen_host}:{cfg.camera.listen_port}",
    })
    out = OscOutput(cfg.osc.destinations, watch=watch)
    log.info("sending OSC to %s", ", ".join(cfg.osc.destinations))
    try:
        commands = OscCommandServer(cfg.osc.listen_host, cfg.osc.listen_port, cfg.osc.prefix, watch=watch)
    except OSError as e:
        log.error("cannot listen on %s:%d (%s); is another engine running?",
                  cfg.osc.listen_host, cfg.osc.listen_port, e)
        return 3

    camera = None
    if cfg.camera.enabled:
        from .camera import CameraRelay
        from .engine import aim_room

        camera = CameraRelay(out, cfg.osc.prefix, cfg.camera.stale_after_s, watch=watch,
                             room=aim_room(cfg.targets))
        try:
            camera.listen(cfg.camera.listen_host, cfg.camera.listen_port)
        except OSError as e:
            log.warning("cannot listen for the camera on %s:%d (%s); running without it",
                        cfg.camera.listen_host, cfg.camera.listen_port, e)
            camera = None

    keyboard = not args.no_keyboard and sys.stdin.isatty() and (cfg.source.kind == "sim" or args.sim_headsets)
    closers = []
    if cfg.source.kind == "none":
        from .sources.none import NoSource

        source = NoSource()
    elif cfg.source.kind == "sim":
        from .sources.sim import SimSource

        source = SimSource()
    elif cfg.source.kind == "muse_direct":
        source = make_headset_manager(cfg, simulated=args.sim_headsets, keyboard=keyboard)
        if source is None:
            return 4
    else:
        try:
            from .sources.lsl import LslImuSource
        except ImportError as e:
            log.error("headset support is not installed (%s); run: pip install -e '.[muse]'", e)
            return 4
        source = LslImuSource(cfg.muse)

    app = App(cfg, source, out, commands=commands, setups=setups, camera=camera, watch=watch)
    managed = cfg.source.kind == "muse_direct"
    # Staff alerts (ntfy). Built even when off, so the status page can say so.
    notifier = Notifier(cfg.notify)
    app.hooks.append(notifier.hook(source.snapshot if managed else None))
    stop_path = repo_path(STOP_FILE)
    stop_path.unlink(missing_ok=True)  # left from a run that never read it
    app.hooks.append(stop_file_hook(stop_path, app.stop_event.set))

    if cfg.status_page.enabled:
        from .statuspage import StatusPage

        try:
            page = StatusPage(source if managed else None, cfg.status_page.host, cfg.status_page.port,
                              engine=app.page, osc=watch, eeg=app.eeg_feed, notify=notifier)
        except OSError as e:
            log.error("cannot serve the status page on %s:%d (%s)", cfg.status_page.host, cfg.status_page.port, e)
            if managed:
                return 3  # staff need it to choose headsets
        else:
            page.start()
            log.info("OSC monitor on %s/osc", page.address)
            closers.append(page.close)

    if keyboard:
        from .sim.keyboard import HEADSETS_HINT, SimKeyboard

        if args.sim_headsets:  # drive whichever fake headset is connected
            kb = SimKeyboard(source.worker.driver, app.engine, app.stop_event.set, hint=HEADSETS_HINT)
        else:
            kb = SimKeyboard(source, app.engine, app.stop_event.set)
        app.hooks.append(kb)
        closers.append(kb.close)

    if cfg.source.kind == "muse" and cfg.muse.manage_stream:
        from .supervisor import MuseStreamSupervisor

        app.supervisor = MuseStreamSupervisor(cfg.muse, on_restart=source.reset, on_error=app.on_stream_error)

    def stop(signum, _frame):
        log.info("received signal %d", signum)
        app.stop_event.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if hasattr(signal, "SIGBREAK"):  # Windows: Ctrl+Break in the console
        signal.signal(signal.SIGBREAK, stop)

    notifier.start()
    notifier.engine_started()
    error: BaseException | None = None
    try:
        app.run()
    except BaseException as e:
        error = e
        raise
    finally:
        closers.append(lambda: notifier.engine_stopped(error))  # "Engine stopped", flush, delete the marker
        for close in closers:
            close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
