"""Record a bench session: raw Muse EEG (+ IMU), under known conditions, with spoken prompts.

For tuning the EEG quality thresholds and blinks, and checking the band powers. Staff-only,
with the participant's consent, under a code (P01), never during visits:
nc-engine itself never records EEG.

    python bench/eeg/record.py --participant P01 --headset E
    python bench/eeg/record.py --participant P01 --headset E --quick --no-voice   # 2-minute dry run
    python bench/eeg/record.py --participant T1 --fake-headset --quick             # no Muse needed
    python bench/eeg/record.py --participant S01 --headset E --stand-check         # streams off a head

Connects in-process exactly as nc-engine does (`muse_direct`, same preset, same
arrival timestamps), so STOP nc-engine first: a Muse accepts one Bluetooth
connection. Lift the headset off its stand to confirm it, then put it back:
the session starts on the stand. Writes bench/eeg/recordings/<participant>_<date-time>/
(see session.py); then run analyse.py on that folder.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

import protocol  # noqa: E402
from session import EegWriter, EventWriter, ImuWriter, PpgWriter, write_meta  # noqa: E402

from neurocinema.config import ConfigError, load_config  # noqa: E402
from neurocinema.eeg import CHANNELS, VERDICT_WORDS, EegProcessor  # noqa: E402

SHORT = {"good": "good", "ok": "ok", "bad": "BAD", "off": "OFF", "waiting": ".."}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--participant", required=True, help="a code such as P01 (no names)")
    p.add_argument("--headset", help="label from [headsets] registry (default: the only one there)")
    p.add_argument("--out", type=Path, default=HERE / "recordings")
    p.add_argument("-c", "--config", type=Path, action="append",
                   help="engine config (default config/installation.toml, then config/local.toml)")
    p.add_argument("--quick", action="store_true", help="short protocol (about 2 minutes) for a dry run")
    p.add_argument("--no-voice", action="store_true", help="do not speak the prompts (macOS `say`)")
    p.add_argument("--wait-s", type=float, default=120.0, help="give up if the headset is not confirmed in time")
    p.add_argument("--fake-headset", action="store_true", help="a simulated headset, to try the recorder")
    p.add_argument("--stand-check", action="store_true",
                   help="the stand check protocol: stand, in hands, on head, stand (what EEG and /heart "
                        "carry off a head); then analyse.py prints the stream report")
    return p.parse_args(argv)


class Voice:
    def __init__(self, enabled: bool):
        self.cmd = shutil.which("say") if enabled else None
        self._proc: subprocess.Popen | None = None

    def say(self, text: str) -> None:
        if not self.cmd:
            return
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        self._proc = subprocess.Popen([self.cmd, text])


def open_headset(cfg, label: str | None, fake: bool):
    from neurocinema.cli import SIM_BATTERY, make_headset_manager

    if fake:
        cfg.headsets.registry = [f"{x}=Muse-SIM{x}" for x in SIM_BATTERY]
        label = label or "B"
    try:
        labels = [x for x, _ in cfg.headsets.entries()]
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if label is None and len(labels) == 1:
        label = labels[0]
    if label not in labels:
        print(f"--headset must be one of {labels or 'the [headsets] registry (empty)'}", file=sys.stderr)
        return 2
    manager = make_headset_manager(cfg, simulated=fake)
    if manager is None:
        return 4
    print(f"Connecting to headset {label} (nc-engine must be stopped)... then lift it to confirm, "
          "and put it back on its stand.")
    manager.submit("select", label)
    return manager, label


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", args.participant):
        print("--participant must be a short code such as P01 (letters, digits, - or _)", file=sys.stderr)
        return 2
    paths = args.config or [p for p in (ROOT / "config/installation.toml", ROOT / "config/local.toml") if p.exists()]
    try:
        cfg = load_config(paths)
    except (ConfigError, OSError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    cfg.source.kind = "muse_direct"
    cfg.eeg.enabled = True  # PPG stays as configured: it picks the headset preset, as in the museum
    kind = "stand" if args.stand_check else "tuning"
    steps = protocol.build(quick=args.quick, kind=kind)
    if args.stand_check and not cfg.heart_rate.enabled:
        print("note: heart_rate.enabled is false in this config, so the headset sends no PPG and the "
              "stand check cannot measure /heart", file=sys.stderr)

    opened = open_headset(cfg, args.headset, args.fake_headset)
    if isinstance(opened, int):
        return opened
    manager, label = opened
    deadline = time.monotonic() + args.wait_s
    last_message = None
    while not manager.connected():
        manager.poll()
        manager.poll_eeg()
        manager.poll_ppg()
        if manager.message != last_message:
            print(f"  {manager.message}")
            last_message = manager.message
        if time.monotonic() > deadline:
            print("Headset not confirmed in time.", file=sys.stderr)
            manager.close()
            return 3
        time.sleep(0.05)

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = args.out / f"{args.participant}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    eeg = EegWriter(folder / "eeg.csv")
    imu = ImuWriter(folder / "imu.csv")
    events = EventWriter(folder / "events.csv")
    ppg = PpgWriter(folder / "ppg.csv") if cfg.heart_rate.enabled else None
    voice = Voice(not args.no_voice)
    cfg.eeg.aux = False  # the recording keeps the four electrodes
    live = EegProcessor(cfg.eeg)  # the engine's own verdicts, shown while recording
    t0 = manager.now()
    meta = {
        "participant": args.participant,
        "started": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "clock_t0": t0, "time_time_t0": time.time(),
        "headset": label, "headset_name": dict(cfg.headsets.entries()).get(label),
        "ppg_on": cfg.heart_rate.enabled, "preset": "p50" if cfg.heart_rate.enabled else "default (p21)",
        "simulated": args.fake_headset,
        "protocol": {"version": 1, "kind": kind, "quick": args.quick,
                     "phases": [s.name for s in steps if s.kind == "phase"]},
        "eeg_config": asdict(cfg.eeg),
        "heart_rate_config": asdict(cfg.heart_rate),
        "config_files": [str(p) for p in paths],
        "tool": "bench/eeg/record.py",
    }
    write_meta(folder / "meta.json", meta)
    print(f"\nRecording to {folder} ({protocol.duration_s(steps) / 60:.1f} min). Ctrl-C stops.\n")

    idx = 0
    blinks = 0
    was_connected = True
    next_status = next_flush = 0.0
    aborted = False
    try:
        while idx < len(steps):
            for s in manager.poll():
                imu.sample(s)
            for c in manager.poll_eeg():
                eeg.chunk(c.t, c.data, c.lost_before)
                live.add([c])
                blinks += len(live.blinks())
            for r in manager.poll_ppg():
                if ppg is not None:
                    ppg.reading(r)
            now = manager.now()
            while idx < len(steps) and now - t0 >= steps[idx].t:
                st = steps[idx]
                events.event(now, st.kind, st.name, st.text)
                tag = st.name.upper() if st.kind == "phase" else ">>"
                print(f"\r\x1b[2K[{now - t0:6.1f} s] {tag:8s} {st.text}")
                voice.say(st.text)
                idx += 1
            connected = manager.connected()
            if connected != was_connected:
                events.event(now, "status", "stream_back" if connected else "stream_lost")
                print(f"\r\x1b[2K[{now - t0:6.1f} s] headset {'back' if connected else 'LOST'}")
                was_connected = connected
            if now >= next_status:
                next_status = now + 0.5
                r = live.update(now)
                cells = []
                for i, ch in enumerate(CHANNELS):
                    word = VERDICT_WORDS[r.verdict[i]]
                    sd = r.pooled_sd[i]
                    cells.append(f"{ch} {SHORT[word]:4s}" + ("" if math.isnan(sd) else f" {sd:5.1f}uV"))
                cells.append(f"blinks {blinks}")
                print("\r\x1b[2K  " + " | ".join(cells), end="", flush=True)
            if now >= next_flush:
                next_flush = now + 1.0
                eeg.flush()
                imu.flush()
                if ppg is not None:
                    ppg.flush()
            time.sleep(0.01)
    except KeyboardInterrupt:
        aborted = True
        events.event(manager.now(), "phase", "end", "aborted")
        print("\nStopped.")
    finally:
        eeg.close()
        imu.close()
        if ppg is not None:
            ppg.close()
        events.close()
        manager.close()

    meta.update({"aborted": aborted, "duration_s": round(manager.now() - t0, 1),
                 "eeg_chunks": eeg.chunks, "eeg_lost_chunks": eeg.lost, "imu_samples": imu.rows,
                 "ppg_samples": ppg.rows if ppg is not None else 0})
    write_meta(folder / "meta.json", meta)
    print(f"\n\nSaved {folder}: {eeg.chunks} EEG chunks ({eeg.lost} lost), {imu.rows} IMU samples")
    print(f"  analyse:  python bench/eeg/analyse.py {folder}")
    return 1 if aborted else 0


if __name__ == "__main__":
    sys.exit(main())
