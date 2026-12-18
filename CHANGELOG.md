# Changelog

Every pushed commit has its own version (rules: README, "Versioning"). Newest
first, in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.
OSC and config changes are listed under their own heading, so receivers
(TouchDesigner) can scan for them. Versions up to 0.12.2 were numbered
afterwards, from the git history.

## [Unreleased]
The 3D viewer page moves from port 8080 to 8090: Windows can reserve 8080
(Hyper-V/WSL/Docker port ranges), and the viewer then stopped with
`WinError 10013`.
### Changed
- `viewer/nc_viewer.py` serves http://127.0.0.1:8090 by default; `--http-port`
  still picks another. The status pages' "Viewer" links, `nc-start`,
  `nc-cleanup` and the docs follow. The Windows-only `--http-port 8090` in the
  VS Code viewer task is gone (it is the default now).
### Fixed
- A viewer port that can't be opened prints the reason and what to try
  instead of a traceback.

## [0.25.0] - 2026-12-18
Room files: each screen can have its own four gaps to its wall's edges, for
projectors that can't be centred on their walls. Existing room files unchanged.
### Added
- `neurocinema.room.screen_gaps` and `screen_rect`; the viewer's `screenGaps` /
  `screenRect` in `gaze_projection.js`.
- `python -m neurocinema.room` prints each screen's gaps.
- JHU room file: measured size (150 x 240 in) and per-screen gaps.
### Changed
- Viewer (screens drawn, gaze hit, room check targets, gaze line) and camera
  bench (top/bottom divider) use each screen's own rectangle.
### OSC / config
- Room files: new `[screens.left]`, `[screens.middle]`, `[screens.right]`, each
  with `top_m`, `bottom_m`, `left_m`, `right_m` (metres; left and right as seen
  facing that screen). Any gap left out is `screens.inset_m`. A gap that leaves
  no screen, or an unknown gap key, stops the engine with an error.
- Screen centres and column bounds come from each screen's own edges, so they
  move in a room with off-centre gaps.
- `/nc/aimTile`, `/nc/aimUv`: same addresses and ranges. In a room with
  per-screen gaps, v is per screen (screens can differ in height) and u 0.5 is
  not straight ahead when the side screens differ in width. Nothing changes
  for rooms without them.

## [0.24.2] - 2026-12-17
Status page layout: the headsets come first. No OSC, config or API change.
### Changed
- Status page order: Headsets first (under the banner), then Engine, Tools,
  Staff alerts, and Calibration and setup last. Calibrate now, Hand over,
  Headset is on its stand and Re-centre moved from the Engine card to under the
  headset rows (they stay shown without a managed headset).
- The top bar keeps only the links to the other pages (OSC, EEG, Heart,
  Diagram, Viewer); the links to sections of this page are gone.

## [0.24.1] - 2026-12-17
Headset swaps: the lift and the wait on the stand now happen every time, and the
status page walks staff through them. No OSC change. Config: three new keys with
defaults (below); `GET /api/engine` always gives `swap_stand_needed_s`.
### Fixed
- The lift that confirms a chosen headset was one gyro reading over 40 °/s:
  on hardware it came 0.1 s after the lift step opened, in all three swaps on
  2026-12-17, before anyone lifted it. A lift now lasts `confirm_hold_s`
  (0.2 s, dips under 0.1 s allowed), and the first `confirm_ignore_s` (0.5 s)
  of the link are ignored.
- Choosing the same headset again (Stop using headset, then Use this headset on
  the same letter) skipped the wait on the stand: the engine only waited when
  the letter changed. Every staff tap + lift is now a full swap; a reconnect
  after a dropout still is not, so a visitor mid-session is not interrupted.
### Changed
- Headsets are listed one per row instead of a grid of cards: letter badge and
  printed number, a state pill (In use, Chosen, Switched on, Seen … ago, Not
  seen yet) with battery, the pulse and EEG chips and battery chart for the one
  in use, and the button on the right. Rows stack on phones.
- The swap instructions are a four-step stepper above the list, stuck under the
  top bar while the section is in view: new one on, tap its row, lift it, back on
  its stand for N s (the engine's own wait). The step the engine is waiting on
  is lit with a live line: "Connecting…", "Lift it now (N s left)", "Still for
  N of M s…" (or "Picked up too early: put it down"), then "Ready for a
  visitor" for 15 s.
- The simulated headset lifts itself again when chosen a second time.
### OSC / config
- `headsets.confirm_hold_s` = 0.2 and `headsets.confirm_ignore_s` = 0.5 (new):
  how a lift is told from a spike.
- `interaction.swap_stand_s` = 5.0 (new): still time on the stand after each
  swap (at least `imu.idle_bias_min_s`; `idle_floor_min_s` while the headset's
  stand noise is unknown). Same wait as before by default.
- No OSC address changed: the "Engine | OSC io" sheet needs no update.

## [0.24.0] - 2026-12-17
Head shake re-centres again, as an option, off by default. TouchDesigner: check
the "Engine | OSC io" sheet and `docs/osc-contract.csv` (new row marked NEW).
### Added
- Shake re-centre: with it on, a head shake while `active` drops the target
  and, once the head is still (`shake.settle_s`, 0.3 s; `shake.timeout_s`, 3 s,
  at the latest), zeroes yaw as `/nc/cmd/reset` does. No state change (no
  `resetting`), no nod, no selection: only the re-centre from 0.16.0 is back.
  The shake detector (`gestures.py`) is restored as it was.
- Status page: **Head shake re-centres: Off / On** switch in the Engine card,
  with when the last shake was seen; `"shake_recentre"`, `"shake_pending"` and
  `"shake_s_ago"` in `GET /api/engine`.
- Simulator: `h` shakes the head again.
### OSC / config
- New command `/nc/cmd/shake_recentre 0|1` (also `POST /api/engine/shake_recentre`):
  until the engine restarts; not echoed on OSC.
- A shake's re-centre sends `/nc/event reset`, as `/nc/cmd/reset` does
  (`/nc/event shake` stays removed).
- Config: new `[shake]` section (`recentre = false` at startup, detector
  thresholds, `settle_s`, `timeout_s`). `[gestures]` (nod) stays removed and
  its error now points to `[shake]`.

## [0.23.1] - 2026-12-16
### Added
- Room preset `jhu-room` (`config/rooms/jhu-room.toml`): 3.96 x 5.16 m, screens
  on the front, left and right walls. Pick it with `[targets] room = "jhu-room"`.
  No other room or default changes.

## [0.23.0] - 2026-12-11
Head-average band power in dB back on OSC. TouchDesigner: check the
"Engine | OSC io" sheet and `docs/osc-contract.csv` (new rows marked NEW).
### Added
- The /eeg page's dB head average now falls back to every electrode that is on
  when none is ok or good, as the relative one does (it went blank on bad
  contact). Its heading says so.
### OSC / config
- New `/nc/eeg/delta_db` `/nc/eeg/theta_db` `/nc/eeg/alpha_db`
  `/nc/eeg/beta_db` `/nc/eeg/gamma_db`: absolute power in dB (10 log10 uV^2,
  can be negative), head average over the same electrodes as `/nc/eeg/delta`
  ...; all five 0 = unknown. 4 Hz with the relative bands, same gating and
  muting (gate on `/nc/worn`). It does not sum to 1, so it rises with bad
  contact and muscle: read it with `/nc/eeg/quality`. The per-electrode
  `/nc/eeg/bands/<electrode>/db` stays removed.

## [0.22.0] - 2026-12-10
OSC cleanup. TouchDesigner: check the "Engine | OSC io"
sheet and `docs/osc-contract.csv` (removed and parked rows are marked).
### OSC / config
- Removed `/nc/eeg/bands` (the head average as one message) and
  `/nc/eeg/bands/<electrode>` and `/db`. `/nc/eeg/delta` ... `/nc/eeg/gamma`
  (head average, one value per address) stay. Per-electrode bands: `/eeg` page.
- Removed `/nc/eeg/blink`. The detector still runs; blinks show on `/eeg`.
- Removed `/nc/auto_calibrate` (echo). `/nc/cmd/auto_calibrate` stays; the
  status page shows the mode.
- Removed `/nc/setup`, `/nc/calib/imu`, `/nc/calib/room`. `/nc/cmd/snapshot`
  re-sends state, phase, target and worn.
- Removed the camera relay: every `/nc/cam/*`, the engine's port 7004, the
  `[camera]` section (now a config error saying so) and `--no-camera`.
  `bench/camera` is kept, parked. `/nc/phase` gates nothing any more.
- Parked `/nc/status`, `/nc/eeg/status` and `/nc/headset`: new
  `osc.send_status = false` (true streams them again, 2 Hz).
- `/nc/pose`, `/nc/aimTile`, `/nc/aimUv` go out from boot: while no headset
  is connected, a resting pose (0 0 0, straight ahead: the middle screen) with
  the 1 Hz snapshot, and at once when a headset drops (was: nothing, the last
  frame stayed frozen). Every streamed address now reaches TouchDesigner
  within a second of boot. Gate on `/nc/state` as before.
### Added
- Status page: "Calibration and setup" card (setup, IMU calibration, room),
  from `GET /api/engine` → `calibration`.
### Changed
- 3D viewer: setup, calibration, room and headset now come from the status
  page (polled every second), not OSC. Camera views removed.
- `/osc` page: no camera section; parked addresses listed only when
  `osc.send_status` is on.
- `bench/eeg` stream report: head average from `/nc/eeg/<band>`; per-electrode
  bands and blinks from engine state (not OSC).

## [0.21.0] - 2026-12-10
### Added
- `/heart` staff page (http://127.0.0.1:8081/heart), like `/eeg`, for the PPG
  heart rate: the bpm and what is happening (measuring, held, paused by head
  movement, filling, rejected, no data) with countdowns, the quality against
  `min_quality`, and the `/nc/heart` values as sent; 10 s of raw ambient,
  infrared and red with the gyro range; the last estimate's band-passed
  window and its autocorrelation (chosen and highest peak); 5 minutes of
  history (accepted, rejected and would-be estimates, reported bpm, head
  moving, pulse check); `[heart_rate]` read-only.
- While the head moves, the window is still analysed every second for the
  page only ("would-be" estimates), to show whether `motion_dps` pauses more
  than it needs to. Nothing sent or decided changes.
- Channel switch on `/heart`, for testing: click ambient, infrared or red to
  estimate from it until the headset in use changes (logged).
  `POST /api/heart/channel`; the page reads `GET /api/heart`.
- Heart tab on every status page, and a "heart" link in the viewer's headset
  card.
### Fixed
- Viewer: the heart in the headset card showed the unknown placeholder
  (60 bpm, `age_s` -1, since v0.18.0) as a real heart rate. It now needs
  `age_s` >= 0.
### OSC / config
- None. `/nc/heart` is unchanged.

## [0.20.1] - 2026-12-10
### Changed
- EEG: the signal band-pass now includes a notch at the mains frequency
  (`eeg.line_hz`). The 1-45 Hz band-pass alone took 27 dB off 60 Hz but only
  10 dB off 50 Hz, so in Europe mains leaked into the signal, the /eeg traces
  and the quality verdicts. With the notch, either frequency is removed almost
  entirely; the bands (1-44 Hz) lose under 0.5 dB.
- Simulated headsets put their mains pickup at `line_hz` (was always 60 Hz).
- README: how to set the mains frequency for a machine in Europe.
### OSC / config
- `eeg.line_hz` (60 or 50, default 60) now sets the notch as well as the
  line marked on /eeg. Europe: `[eeg] line_hz = 50.0` in `config/local.toml`.
- `/nc/eeg/tp9` ... `/nc/eeg/tp10` (and `/nc/eeg/aux`): less mains in the
  signal, at 60 Hz as well. No address, type or range changes. Quality
  verdicts may rate a little better where mains was strong.

## [0.20.0] - 2026-12-10
### Changed
- EEG: up to 3 chunks lost in a row on the Bluetooth link (about 140 ms) are
  bridged with a straight line in the spectrum buffer, instead of restarting
  the spectrum. On a link losing ~10% of chunks the /eeg spectrum flashed and
  the band powers sat at 0 almost all the time; now they keep flowing. Longer
  losses, or over 1 s without EEG, still restart it (2 s of unknown). The
  bridge only feeds the spectrum and bands: the signal, quality verdicts and
  blinks see real samples only. Bridged chunks carry no 13-44 Hz power, so
  beta and gamma read slightly low on a lossy link.
### OSC / config
- New `eeg.max_fill_chunks` (default 3, 0 = never bridge, 0..10), also in
  `config/installation.toml`.
- `/nc/eeg/bands`, `/nc/eeg/bands/<electrode>` (and `/db`), `/nc/eeg/delta`
  ... `/nc/eeg/gamma`: all 0 (unknown) far less often on a lossy link. No
  address, argument or rate changes.

## [0.19.1] - 2026-12-10
### Changed
- `interaction.idle_floor_factor` 2.0 -> 1.8, the default and in
  `config/installation.toml`. The "as quiet as the stand" line sits closer
  to the headset's stand noise (0.13 deg/s floor: 0.23 deg/s, was 0.26), and
  further below the 0.45 deg/s cap.
### OSC / config
- `interaction.idle_floor_factor` 2.0 -> 1.8. No address, argument or value
  changes.

## [0.19.0] - 2026-12-09
### Changed
- Head pose and aim stream whenever the headset is connected, in every state
  (idle, in_hands, calibrating, active), instead of only while active. Only
  `active` is calibrated for the current visitor.
### OSC / config
- `/nc/pose`, `/nc/aimTile`, `/nc/aimUv`: 30 Hz whenever connected (was: while
  `active`); nothing while disconnected. Outside `active` the values are not
  calibrated for the visitor: before the first calibration pitch and roll are
  0 and yaw counts from the connection; after a session ends they use the last
  visitor's calibration. Receivers that need a calibrated pose gate on
  `/nc/state` = `active`.

## [0.18.0] - 2026-12-09
### Changed
- EEG head average: with no electrode at ok or good, it is now the mean of
  every electrode that is on (bad and off included), instead of unknown. In
  log 99 (headset D, 2026-12-09) EEG arrived cleanly the whole session (21.3
  chunks/s, 0 lost), yet the head average was -1 nearly all the time, because
  the headset was handled, not worn: only one moment of 2+ good electrodes in
  90 min. Off a head the head average is now noise that sums to 1: gate on
  `/nc/worn`.
- A band total under 1e-12 uV^2 (a perfectly flat electrode, simulation only)
  gives no relative powers instead of ratios of rounding noise.
- Unknown values no longer use -1 on the band addresses or `/nc/heart`
  (collaborators' receivers took -1 as a value). `/osc` page warnings,
  `nc-monitor` and the bench stream report follow the new markers.
### OSC / config
- `/nc/eeg/bands`, `/nc/eeg/delta` ... `/nc/eeg/gamma`,
  `/nc/eeg/bands/<electrode>` (and `/db`): unknown is now **all five 0**,
  never -1 (no data, the first 2 s after a connect, every electrode flat, and
  the one-off message with `osc.mute_when_not_worn`). A known relative row sums
  to 1, so five zeros only mean unknown. The head average no longer goes
  unknown for bad contact.
- `/nc/heart`: bpm is never -1. While unknown it sends a placeholder,
  `heart_rate.unknown_bpm` (new key, default 60), with quality 0 and
  **`age_s` -1**. `age_s` -1 is the flag: a measured 60 has `age_s` 0 or more.
  The not-worn / no-data message is now `60 0 -1 0` (was `-1 0 -1 0`).
- New config key `heart_rate.unknown_bpm = 60.0` in `config/installation.toml`
  (must be 0 or more).

## [0.17.4] - 2026-12-08
### Added
- Page shortcuts everywhere: the top bar of the status (`/`), `/osc`, `/eeg`
  and `/diagram` pages gets a "Viewer ↗" tab (the 3D viewer,
  `http://127.0.0.1:8080`, so it opens on the engine computer only). The
  viewer's "engine pages" row gets `diagram ↗`, and all four of its links are
  buttons now. (The 0.17.2 entry listed this by mistake; the code is in this
  version.)
### Changed
- Status page top bar: wider (860 px) for the extra tab. The headline next to
  "Neurocinema" is hidden below 1100 px, since the banner repeats it. The name
  no longer gets squeezed under the version.

## [0.17.3] - 2026-12-08
### Changed
- The engine now notices a put-down: `interaction.idle_floor_factor` 1.6 -> 2.0
  in `config/installation.toml`. In the S01 stand check, gyro spread after the
  put-down settled at 0.20-0.27 deg/s, just above the 1.6x line (0.21 deg/s,
  from a stand floor relearned at 0.13). The engine stayed `active` and
  `/nc/worn` stayed 1 with the headset on its stand. Replaying S01
  (`bench/eeg/recordings/S01_20261208-151320`) at several factors:
  - 1.6: `/nc/worn` never goes back to 0 after the put-down;
  - 2.0: line 0.28 deg/s, `/nc/worn` 0 from 25.4 s after the put-down
    (about 15 s of handling, then `idle_still_s`);
  - 2.5: line 0.36 deg/s, 24.6 s.

  At all three, the stand phase reads `/nc/worn` 0 for about 90%, and the head
  stays `active`. Remaining risk: with a high saved floor (0.259 deg/s seen on
  this headset), 2.0 reaches the 0.45 deg/s cap, near the stillest head seen
  (0.39). Watch for a still visitor dropping to `idle`.
- Docs: what to gate on, from the first stand check on a real headset
  (`bench/eeg`, session S01, headset E, 2026-12-08). Gate the EEG and heart
  rate on `/nc/worn` = 1 alone. `/nc/eeg/quality` cannot tell a stand from a
  head: on the stand AF8 read ok half the time, and after the put-down AF7
  read good (6.7 uV, quieter than on the head). The head average was -1 only
  about 40% of the time on the stand, not "usually". `/nc/heart` sent no
  bpm off a head, but was -1 about half the time on the head too. README
  ("Not worn", OSC reference) and the "Engine | OSC io" sheet (osc-contract
  tab, cells C9, D20, D25-D28) updated, with the local copies in `docs/`.
### OSC / config
- `interaction.idle_floor_factor` 1.6 -> 2.0, the default and in
  `config/installation.toml`. A
  headset put back on its stand now goes `idle` (`/nc/worn` 0) about 25 s
  later, where before it could stay `active` (`/nc/worn` 1).
- No address, argument or value changes. Receivers: stop treating
  `/nc/eeg/quality` ok or good as "worn", and don't expect the head average
  to be -1 on the stand. Gate on `/nc/worn` = 1.

## [0.17.2] - 2026-12-08
### Fixed
- IMU bench replay (`bench/imu/replay.py`): the engine never calibrated, so
  nothing was scored. It calibrates only when asked since 0.16.0
  (`auto_calibrate` off in `config/installation.toml`), and replay sent no
  command. Replay now sends `/cmd/recalibrate`, as TouchDesigner would, 5 s
  after "put on" (`--calibrate-after`). It always turns `auto_calibrate` off,
  so `config/local.toml` doesn't change the result.
- IMU bench target score: with full-height columns (`areas = "full"`, the
  default) the engine's target has no top/bottom, so no prompt was ever on
  target. Only the column has to match now (the area too with a top/bottom
  split). The 3 failing `bench/imu` tests pass.
### Added
- EEG bench stand check (`record.py --stand-check`, about 6 min: stand, in
  hands, on head, stand). It records the PPG (`ppg.csv`) and the
  `[heart_rate]` settings too. `analyse.py --streams` (always on for a stand
  check) replays the session through the whole engine. Per phase and per
  `/nc/worn` value it reports the raw signal's range and RMS, quality,
  per-electrode bands and head average (how often -1), blinks per minute and
  `/nc/heart` (how often -1, and any bpm measured off a head). The replay
  reads the stand noise floor from a copy of `run/stand-noise.json`, looked
  up by Bluetooth name, so `/nc/worn` goes back to 0 on the stand as it does
  in nc-engine. First run on headset E (S01, 2026-12-08).

## [0.17.1] - 2026-12-08
### Added
- "Start Neurocinema" double-click launchers for staff (`.command` on macOS,
  `.bat` on Windows), the counterpart of "Stop Neurocinema": they run the
  cleanup, then open one window each for the engine, monitor and viewer
  (the VS Code task "headset + viewer + monitor", without VS Code). The work
  is in `scripts/nc-start.sh` and `scripts/nc-start.ps1`.

## [0.17.0] - 2026-12-08
### Changed
- EEG and heart rate stream at all times: `osc.mute_when_not_worn` now
  defaults to false (and is false in `config/installation.toml`). The switch
  and its muting stay, as the fallback if the stand's noise bothers
  TouchDesigner.
- The pages follow the actual muted flag: the `/osc` page marks rows "(not
  worn)" only when they are quiet on purpose, the viewer, `/eeg` banner and
  `nc-monitor` say "not from a head" instead of "paused".
### Added
- With muting off, when `/nc/worn` goes to -1 (no data) the EEG signal sends
  0.0 once, so TouchDesigner does not freeze on the last real value.
### OSC / config
- `osc.mute_when_not_worn` default `true` -> `false`. While `/nc/worn` is 0
  (on its stand), `/nc/eeg/<electrode>`, `/nc/eeg/aux`, `/nc/eeg/bands*`,
  `/nc/eeg/<band>`, `/nc/eeg/blink` and `/nc/heart` now keep streaming
  instead of going quiet after one 0.0 / -1.
- Gate on `/nc/worn`: the raw signal, bands, head average and blinks are only
  meaningful while it is 1 (or 2 with `/nc/eeg/quality` ok or good). On the
  stand the per-electrode bands look like real data (relative values that sum
  to 1): gate on `/nc/worn` and `/nc/eeg/quality`.
- `/nc/worn` -> -1: `/nc/eeg/<electrode>` 0.0 once; the bands (4 Hz) and
  `/nc/heart` (2 Hz) go on as -1 (`/nc/heart` `-1 0 -1 0` from then on: pulse
  history cleared).

## [0.16.1] - 2026-12-08
### Changed
- `interaction.min_dwell_s` default from 0.4 s to 1 s: `/nc/progress/dwell`
  now takes 1 s of facing a target to reach 1.
### OSC / config
- `/nc/progress/dwell`: same address and range, rises over 1 s instead of
  0.4 s. `config/installation.toml` sets `min_dwell_s = 1.0`.

## [0.16.0] - 2026-12-08
### Removed
- The `resetting` state: the engine has five states now (`disconnected`,
  `idle`, `in_hands`, `calibrating`, `active`).
- Nod and shake detection (`gestures.py`): head movement no longer selects or
  re-centres. Re-centring is `/nc/cmd/reset` only (the status page's
  Re-centre, the reset tag on `/diagram`, `r` in the simulator; `n` and `h`
  are gone).
- Selection in the engine: no selected target, nod cooldown or yaw pull
  towards the selected screen. TouchDesigner decides what was chosen from
  `/nc/state/target` and `/nc/progress/dwell`.
### Changed
- `/nc/cmd/recalibrate` (and `/nc/cmd/start`) from `active` ends the visitor's
  session, as a handover does: the target drops and the EEG and heart-rate
  history is cleared. TouchDesigner can start the next visitor with a
  calibration, without a handover first. A reconnect mid-visit still resumes
  in `in_hands`.
- `/nc/progress/dwell` no longer pauses after a selection: it rises over
  `min_dwell_s` of facing the same target and stays at 1 until the target
  changes.
- `/diagram` and the status page: `resetting`, head shake and nod are gone;
  new `recalibrate` arrow from Active to Calibrating, `reset` drawn as a loop
  on Active. Viewer: no selection flash, no recentre bar.
- `bench/imu/replay.py` scores aim only (the protocol's nod and shake prompts
  replay as plain head movement).
### OSC / config
- `/nc/state`: `resetting` is no longer sent.
- `/nc/state/target`: one argument, the surface (`"-1"` = none); the `age_s`
  argument is gone. `/nc/cmd/setup` sends `/nc/state/target -1`.
- `/nc/state/selected` and `/nc/progress/recentre` are no longer sent.
- `/nc/event`: `nod`, `shake`, `selected` and `nod_ignored` are no longer sent
  (`reset`, `calibrated`, `setup` ... are unchanged).
- `/nc/calib/imu` yaw_corrected_deg now counts only `/nc/cmd/reset`.
- `/nc/cmd/phase` and `/nc/phase` stay; they only gate the parked camera
  relay's selections now. `/nc/cam/*` is unchanged.
- Config: `[gestures.nod]`, `[gestures.shake]`, `interaction.nod_cooldown_s`,
  `interaction.reanchor_gain`, `interaction.reset_settle_s` and
  `interaction.reset_timeout_s` are removed; a config file that still sets
  one stops the engine with an error saying why. `interaction.min_dwell_s`
  stays (the dwell's full-scale time) and must be positive.

## [0.15.1] - 2026-12-08
### Added
- `/diagram`: the purple command tags (recalibrate, handover, idle, reset) can
  be clicked. A box on the page names the command and what it does, and sends
  it only on Send (Cancel, Escape or a click elsewhere closes it; it closes by
  itself after 10 s). Same commands and the same "when" rules as the status
  page's buttons (Send is greyed out with the reason otherwise).

## [0.15.0] - 2026-12-08
### Removed
- The `muse` headset source: `muselsl stream` run and restarted by the engine,
  read over LSL (`sources/lsl.py`, `supervisor.py`, `musestream.py` and their
  tests), the `--unmanaged` option and its VS Code tasks. Headsets now only
  connect in-process (`muse_direct`). The `psutil` and `pylsl` dependencies go
  with it (muselsl still pulls in pylsl, so liblsl is still needed).
- `bench/imu/record.py --source`: recordings always use the in-process
  connection.
### Changed
- `source.kind` defaults to `muse_direct` (was `muse`).
- README: running, first session, failures and file map describe the
  in-process link only; new "Parked and decided" section (camera bench parked,
  phone relay decided against, LSL removed). Camera bench README marked parked.
### OSC / config
- `/nc/status/stream` and `/nc/status/error` are no longer sent: receivers
  listening for them (e.g. a "call staff" on `stream_unrecoverable`) should use
  `/nc/headset` (phase `reconnecting`, alert `offline`) instead.
- `/nc/cmd/restart_stream` now reconnects the current headset (it restarted
  muselsl).
- `source.kind = "muse"` or a `[muse]` section in a config file now stops the
  engine with an error naming the replacement: set `[headsets] registry` and
  `source.kind = "muse_direct"` (the new default).

## [0.14.1] - 2026-12-08
### Fixed
- LSL source: the clock sync is measured when the inlets open, not on the
  first pull in the main loop, and freshness is judged after a pull, so a slow
  first pull no longer makes fresh data look stale and drop the inlets.

## [0.14.0] - 2026-12-08
### Added
- Staff page `/diagram` on the status page port (8081): the engine's state
  diagram with the current state highlighted live, the progress tags
  (calibration, putdown, recentre, dwell) filling as they run, and the command
  tags (recalibrate, handover, idle, reset) flashing when TouchDesigner or a
  status page button sends them. Read-only; polls `/api/engine` and `/api/osc`.
- "Diagram" link in the top bar of the status, OSC and EEG pages.
- Test that fails when an engine state is added or removed and the diagram is
  not redrawn to match.

## [0.13.0] - 2026-12-06
### Changed
- The engine's alive signal is renamed `/nc/engineHeartbeat`, so it can't be
  mistaken for the wearer's heart rate (`/nc/heart`). Viewer, `oscwatch`,
  `monitor`, OSC recordings, README and tests follow.
### OSC / config
- `/nc/heartbeat` → `/nc/engineHeartbeat` (same argument: uptime_s, 1 Hz,
  always). Breaking: receivers (TouchDesigner OSC In CHOP, staff fault
  check) must listen on the new address. `/nc/cam/heartbeat` (camera bench →
  engine, internal) is unchanged.

## [0.12.3] - 2026-12-06
### Added
- One version number for everything, kept only in `src/neurocinema/__init__.py`
  (`pyproject.toml` reads it), and this changelog.
- The version is shown in the engine start log line, the status, OSC and EEG
  pages (top bar), the viewer (engine card), the ntfy "Engine started" and
  "Engine restarted" messages, and OSC recordings.
- `GET /api/version` on the status page.
### OSC / config
- `/nc/event engine_started` now carries the engine version as a second
  argument (`engine_started 0.12.3`). Additive: receivers matching only the
  first argument need no change.
- OSC recordings: `nc_version` in the first (meta) line, and `engine_version`
  in the end summary when `engine_started` was recorded. Older files still play.

## [0.12.2] - 2026-12-06
### Changed
- Sticky top bar on every engine page, ntfy links, Firefox scroll fix (commit 3ebe057).

## [0.12.1] - 2026-12-06
### Added
- "Stop Neurocinema" double-click launchers for staff, Mac and Windows (commit fd5e735).

## [0.12.0] - 2026-12-04
### Added
- Staff alerts through ntfy, per-alert switches, a test panel on the status page,
  Windows setup (commit 265d27f).
### OSC / config
- New `[notify]` and `[notify.messages]` config sections (off by default).

## [0.11.1] - 2026-12-04
### Added
- EEG and heart rate pause while the headset rests on its stand (commit 00a17f7).
### OSC / config
- New `/nc/worn`; `/nc/eeg/*` and `/nc/heart` stay quiet while not worn.

## [0.11.0] - 2026-12-04
### Changed
- State machine v2: `in_hands` state, handover, calibration-mode switch, nod
  selection event (commit ef0d69e).
### OSC / config
- New engine state `in_hands`; `selected` state removed in favour of a nod
  selection event; `auto_calibrate` switch and `handover` command.

## [0.10.7] - 2026-12-04
### Changed
- Progress values send 1.0 when done, then 0; camera dwell unsticks after a
  selection (commit f745101).
### OSC / config
- Progress addresses now end on 1.0 before returning to 0.

## [0.10.6] - 2026-12-03
### Changed
- Lighter /eeg page polling and redraws; single-thread viewer OSC receiver (commit 5a98889).

## [0.10.5] - 2026-12-03
### Fixed
- Repeating faults are throttled in the log; stuck "connecting" fixed (commit 9027d8f).

## [0.10.4] - 2026-12-03
### Changed
- Viewer panels regrouped (commit c0f0324).

## [0.10.3] - 2026-12-03
### Changed
- `aimUv` u spans the three screens as one strip (commit 1cbdb77).
### OSC / config
- `/nc/aimUv` u: 0..1 across all three screens, not per screen.

## [0.10.2] - 2026-12-03
### Added
- EEG signal, quality (BrainWaves style), band powers, blinks; the /eeg page (commit 6a80294).
### OSC / config
- New `/nc/eeg/*` signal, quality and blink addresses.

## [0.10.1] - 2026-12-03
### Changed
- three.js and fonts vendored: the viewer works offline (commit 678cf43).

## [0.10.0] - 2026-12-02
### Added
- EEG band powers and a bench recorder (commit d52b8dd).
### OSC / config
- New `/nc/eeg/...` band power addresses; `[eeg]` config section.

## [0.9.3] - 2026-12-02
### Changed
- `/nc/aimTile` split out of `/nc/aimUv` (commit 822a0db).
### OSC / config
- New `/nc/aimTile` (tile); `/nc/aimUv` carries u v only.

## [0.9.2] - 2026-12-01
### Added
- Keyboard-driven simulated headsets; clearer staff steps (commit 57c8f45).

## [0.9.1] - 2026-12-01
### Changed
- After a swap, the engine stays idle until the headset is on its stand (commit 0faf375).

## [0.9.0] - 2026-12-01
### Changed
- Full-height columns are the default selection areas (commit e3b41b5).
### OSC / config
- Default `areas = "full"`: `/nc/target` row is `none`; set `areas = "split"`
  for top/bottom.

## [0.8.3] - 2026-11-30
### Added
- Put-down detection from stand noise (commit 7adf19d).

## [0.8.2] - 2026-11-30
### Added
- `/nc/gaze` per wall (commit c83b0d7).
### OSC / config
- New `/nc/gaze` messages, one per wall.

## [0.8.1] - 2026-11-29
### Fixed
- Missing bash setup scripts (commit 5278780).

## [0.8.0] - 2026-11-29
### Added
- Room presets: `onx`, `mit-museum` (commit ae36277).
### OSC / config
- `[targets] room` picks `config/rooms/<room>.toml`.

## [0.7.7] - 2026-11-27
### Added
- PowerShell twins of the VS Code tasks (commit 724f2a9).

## [0.7.6] - 2026-11-24
### Added
- Environment setup task (commit 0d60436).

## [0.7.5] - 2026-11-17
### Fixed
- Headset reconnect loop (commit 796af15).

## [0.7.4] - 2026-11-17
### Added
- Headset picker in the recording tasks (commit 3fe5642).

## [0.7.3] - 2026-11-16
### Added
- Stand IMU recording tasks (commit f0d3d4f).

## [0.7.2] - 2026-11-16
### Fixed
- Heart rate without EEG (commit 4c4cb97).

## [0.7.1] - 2026-11-16
### Added
- Live OSC monitor page (/osc) (commit a9fb1e2).

## [0.7.0] - 2026-11-12
### Added
- PPG heart rate (commit ec424cf).
### OSC / config
- New `/nc/heart`.

## [0.6.3] - 2026-11-12
### Added
- Battery trace (commit afc2fb2).

## [0.6.2] - 2026-11-11
### Added
- OSC record and playback: `nc-osc-record`, `nc-osc-play` (commit ba94d35).

## [0.6.1] - 2026-11-11
### Added
- The engine is the camera's OSC hub; no-headset mode (commit 7dc665b).
### OSC / config
- Camera messages relayed by the engine under `/nc/cam/...`.

## [0.6.0] - 2026-11-10
### Added
- Named selection setups, switchable live over OSC; VQF is the default
  orientation backend (commit a54f908).
### OSC / config
- New `/nc/cmd/setup <name>` and `/nc/setup`; default `imu.backend = "vqf"`.

## [0.5.4] - 2026-11-09
### Added
- Status page: calibrate, put down, re-centre buttons (commit 5d4b8c4).

## [0.5.3] - 2026-11-08
### Added
- Viewer camera and calibration OSC (commit 4927a47).
### OSC / config
- New calibration messages (`/nc/calib/...`).

## [0.5.2] - 2026-11-08
### Changed
- Screens read from `config/room.toml` (commit 08a3c1d).
### OSC / config
- New room geometry config file.

## [0.5.1] - 2026-11-08
### Added
- VQF orientation backend behind a switch (commit 2b337fe).
### OSC / config
- New `imu.backend` key.

## [0.5.0] - 2026-11-08
### Added
- Idle gyro bias learning on the stand (commit 6c5cd3f).

## [0.4.3] - 2026-11-08
### Added
- Camera up/down pointing (commit 1c5d667).

## [0.4.2] - 2026-11-08
### Fixed
- muselsl duplicate IMU timestamps (commit 251ce9e).

## [0.4.1] - 2026-11-07
### Added
- Headset manager and simulated headsets (commit c297db4).

## [0.4.0] - 2026-11-07
### Added
- `muse_direct` BLE source and the status page (commit 1310047).

## [0.3.0] - 2026-11-05
### Added
- Camera bench (commit e3d7902).

## [0.2.1] - 2026-11-04
### Added
- VS Code tasks (commit ac7d7b3).

## [0.2.0] - 2026-11-04
### Added
- Three.js 3D viewer (commit 4b63940).

## [0.1.0] - 2026-10-20
### Added
- Engine core: IMU fusion, nod and shake, targets, OSC, LSL source,
  simulator, supervisor (commit fdfbbcc).
