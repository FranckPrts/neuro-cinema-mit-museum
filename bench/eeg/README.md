# EEG bench: record raw EEG under known conditions, tune the quality verdict

Records the Muse's raw EEG (four electrodes, 256 Hz) and IMU while a
participant follows spoken prompts, then replays it through the engine's own
EEG code (`src/neurocinema/eeg.py`) to show, per condition and electrode,
what the engine decides and why, and to suggest quality thresholds
(`[eeg.quality]`). The live /eeg page (http://127.0.0.1:8081/eeg) shows the
same numbers while nc-engine runs; the bench is for comparing known conditions.

**This is raw EEG.** Staff-only bench sessions, with the participant's
consent, under a code (`P01`), never during visits. `nc-engine` never records
EEG. Recordings go to `bench/eeg/recordings/`, which git ignores; keep them off
shared drives.

## Recording (about 5.5 minutes)

1. **Stop `nc-engine`**: a Muse accepts one Bluetooth connection, and the
   recorder connects to it the way the engine does (`muse_direct`, same preset,
   same timestamps).
2. Run, with the headset's label from `[headsets] registry`:

   ```bash
   python bench/eeg/record.py --participant P01 --headset E
   ```

   Lift the headset off its stand when asked (that confirms it), then **put it
   back on the stand**: the session starts there. Follow the voice:

   | Phase | Seconds | What to do | What it shows |
   |---|---|---|---|
   | stand | 30 | headset on its stand | what "no contact" looks like on this headset |
   | put_on | 30 | put it on and settle it | (skipped in the analysis) |
   | open | 45 | still, eyes open, middle screen | the baseline |
   | closed | 45 | still, eyes closed, relaxed | alpha should rise: the pipeline works |
   | blinks | 20 | blink at each prompt | one blink found per prompt; delta on AF7 / AF8 |
   | clench | 24 | clench / relax at the prompts | gamma, mostly TP9 / TP10 (may read bad while clenched) |
   | look | 40 | look around the screens | head movement |
   | watch | 60 | watch the middle screen, relaxed | the real use |
   | off | 30 | take it off, back on the stand | "no contact" again |

   While it records, the bottom line shows the engine's live verdict per
   electrode with its pooled SD, and the blinks found, e.g. `TP9 good   8.2uV | ... | blinks 4`.

   `--quick` runs a 2-minute version; `--no-voice` prints the prompts only;
   `--fake-headset` tries it all without a Muse.

3. Analyse:

   ```bash
   python bench/eeg/analyse.py bench/eeg/recordings/P01_20261202-091500
   ```

## Reading the analysis

**Per phase and electrode**: the share of the time the engine called it good,
ok, bad or off, and the **pooled SD** it decided from: the median of 250 ms
standard deviations of the band-passed (1–45 Hz) signal over 3 s, in µV,
with its 5th, 95th and 99th percentiles. Below `off_below_uv` (1.5) = off
(flat, or railed at ±1000 µV), from `ok_from_uv` (15) = ok, from `bad_from_uv`
(22.5) = bad (README, "Tuning EEG signal quality and blinks").

Then **band powers** per phase (the median head-average share), with
`unknown` = no ok or good electrode, and the head's turn rate. Eyes closed
should show more alpha than eyes open; if not, the contact is suspect. Then
the **blinks** found per phase: about one per prompt in `blinks`, few
elsewhere (natural blinks, or false alarms from eye movements in `look`).

**The suggestion** raises `ok_from_uv` just enough that the still worn phases
(open, closed, watch) read good: their largest 95th-percentile pooled SD, plus
20 %, never below the defaults (one calm session must not shut out the next
visitor), and `bad_from_uv` at 1.5 × that, as in BrainWaves. It then checks the
stand: a `WARNING` means the stand and a head would look the same with those
values (a floating electrode can, the method only calls flat signals off). The
analysis is replayed with the suggestion, so you see what it changes. Try
your own values (dotted keys, any `[eeg]` setting):

```bash
python bench/eeg/analyse.py SESSION --set quality.ok_from_uv=20 --set quality.bad_from_uv=30
```

When the values look right on a few people and headsets, put them in
`[eeg.quality]` in `config/installation.toml` (for everyone) or `config/local.toml`
(this machine), and restart the engine.

## Stand check: what the streams carry off a head

Since 0.17.0, EEG (raw signal, quality, head-average bands) and
`/nc/heart` stream whatever `/nc/worn` says, and TouchDesigner gates on
`/nc/worn`. The stand check measures what a headset on its stand (and in
someone's hands) actually sends, against the same headset on a head.

1. Stop `nc-engine`. Make sure `heart_rate.enabled = true` (the installation
   default: preset p50, which has PPG on). Without it there is no `/nc/heart` to measure.
2. Put the headset on its stand, switched on, then run:

   ```bash
   python bench/eeg/record.py --participant S01 --headset E --stand-check
   ```

   Lift it to confirm it when asked, then **put it back on the stand and don't
   touch it**. Follow the voice (about 6 minutes):

   | Phase | Seconds | What to do |
   |---|---|---|
   | stand | 120 | on its stand, untouched (the museum's idle headset) |
   | in_hands | 60 | hold it, turn it over slowly, touch the sensors; don't put it on |
   | put_on | 30 | put it on and settle it (skipped in the analysis) |
   | on_head | 90 | still, eyes open, middle screen, blink normally: the comparison |
   | stand_after | 60 | back on its stand, untouched |

   `--quick` (about 2 minutes) is a dry run, not a measurement.
3. Analyse. A stand-check session always prints the stream report:

   ```bash
   python bench/eeg/analyse.py bench/eeg/recordings/S01_<date-time>
   ```

The stream report replays the session through the whole engine (`App`: state,
`/nc/worn`, heart rate, EEG), as the installation runs it. Muting is off, so
everything streams. `auto_calibrate` is off, and `/cmd/recalibrate` is sent,
as TouchDesigner would send it, when `put_on` ends. It reads the headset's
stand noise floor from `run/stand-noise.json` (through a copy; it never writes
the file): that floor is how the engine sees a put-down, so `/nc/worn` can go
back to 0. If the headset has no floor yet, the report warns. Run `nc-engine`
once with that headset on its stand, then analyse again. Per phase, and then per
`/nc/worn` value (what a receiver that gates on `/nc/worn` gets), it shows:

- `/worn`: share of time at each value, and why;
- raw signal sent (`/nc/eeg/tp9` …): min, 1st and 99th percentile, max, RMS in µV;
- quality (`/nc/eeg/quality`): good / ok / bad / off / waiting per electrode;
- bands per electrode (not sent over OSC since 0.22.0, the /eeg page only; read
  from the engine's state): how often unknown (all 0), the median
  of each band otherwise, and their sum (1 means real-looking shares, even
  from a floating electrode);
- head average (`/nc/eeg/delta` … `/nc/eeg/gamma`, one band per address): how often unknown (all 0: no data, filling or all flat; with no ok or good electrode it falls back to all of them);
- blinks per minute (not sent over OSC since 0.22.0, the /eeg page only; the
  blinks the engine's detector found): any off a head are false;
- `/nc/heart`: how often -1, and the bpm sent otherwise. Off a head it
  separates bpm **measured** there (false) from a head's last bpm still
  **held** after the put-down (`heart_rate.hold_s`).

It ends with a few lines comparing the off-head phases with `on_head`.
`--streams` adds the same report to a tuning session (it has stand and
off phases, but no in-hands phase, and older sessions have no PPG).

## Tips for useful sessions

- Record **each headset** once, and **two or three people** with different
  hair; TP9 / TP10 behind the ears vary most.
- Record in the **room itself**: mains pickup depends on the cables and
  screens around (the /eeg spectrum shows it as a line at 60 Hz).
- Note anything odd in the participant code's session (`P01-hair`, `E-wet`),
  not names.
- Wetting the ear pads a little is a fair test of how much is contact.

Tests: `python -m pytest bench/eeg` (the stand check runs on a simulated session).
