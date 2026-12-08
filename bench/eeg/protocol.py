"""The EEG bench protocol: known conditions, in a fixed order, with spoken prompts.

About 5.5 minutes (`quick` is about 2 minutes, for a dry run):

  stand    headset on its stand, switched on: what "no contact" looks like
  put_on   put it on and settle it: ear pads behind the ears, forehead sensors
           flat on the skin, hair moved aside
  open     still, eyes open, looking at the middle screen
  closed   still, eyes closed, relaxed (alpha should rise: checks the pipeline)
  blinks   a blink at every prompt (delta on AF7 / AF8)
  clench   clench the jaw at every prompt, relax at the next (gamma, mostly TP9 / TP10)
  look     look around the screens as when choosing (head movement)
  watch    watch the middle screen as if the film plays: the real use
  off      take it off and put it back on the stand

The contact thresholds should call every electrode "good" in the worn phases
(open to watch) and "off" on the stand; the analyser (analyse.py) shows how
far apart the two are on this headset and this person.

The stand check (`build(kind="stand")`, `record.py --stand-check`, about 6
minutes, `quick` about 2) measures what the streams carry when nobody wears the
headset. Since 0.17.0, EEG and /heart stream whatever /nc/worn says:

  stand        on its stand, untouched (the museum's idle headset)
  in_hands     held and turned over in the hands, not put on
  put_on       put it on and settle it (skipped in the analysis)
  on_head      worn, still, eyes open: the comparison
  stand_after  back on its stand
"""

from __future__ import annotations

from dataclasses import dataclass

WORN = ("open", "closed", "blinks", "clench", "look", "watch", "on_head")
NOT_WORN = ("stand", "off", "stand_after")
SKIPPED = ("put_on",)  # changing over: left out of the analysis


@dataclass(frozen=True)
class Step:
    t: float  # seconds after the start
    kind: str  # "phase" or "prompt"
    name: str  # phase name, or blink / clench / relax
    text: str  # what is said and shown


# (name, seconds, quick seconds, what is said, repeated prompt (name, text, every s) or None)
PHASES = (
    ("stand", 30, 12, "Leave the headset on its stand.", None),
    ("put_on", 30, 15, "Put the headset on. Ear pads behind the ears, forehead sensors flat on the skin, "
                       "hair out of the way.", None),
    ("open", 45, 15, "Keep still. Eyes open, look at the middle screen.", None),
    ("closed", 45, 15, "Close your eyes and relax. Keep still.", None),
    ("blinks", 20, 10, "Eyes open. Blink each time you hear blink.", ("blink", "Blink.", 2.5)),
    ("clench", 24, 12, "Clench your jaw when you hear clench, relax when you hear relax.",
     (("clench", "Clench."), ("relax", "Relax."), 3.0)),
    ("look", 40, 15, "Look around the screens slowly, as if choosing a film.", None),
    ("watch", 60, 20, "Watch the middle screen, as if the film was playing. Relax.", None),
    ("off", 30, 12, "Take the headset off and put it back on its stand.", None),
)

# The stand check: what the streams carry off a head, against one head.
STAND_PHASES = (
    ("stand", 120, 30, "Leave the headset on its stand. Do not touch it.", None),
    ("in_hands", 60, 20, ("Pick the headset up and hold it in your hands. Turn it over slowly, "
                          "touch the sensors. Do not put it on."), None),
    ("put_on", 30, 15, ("Put the headset on. Ear pads behind the ears, forehead sensors flat on the skin, "
                        "hair out of the way."), None),
    ("on_head", 90, 30, "Keep still. Eyes open, look at the middle screen. Blink normally.", None),
    ("stand_after", 60, 20, "Take the headset off and put it back on its stand. Do not touch it.", None),
)
PROTOCOLS = {"tuning": PHASES, "stand": STAND_PHASES}


def build(quick: bool = False, kind: str = "tuning") -> list[Step]:
    """`kind`: "tuning" (the quality and blink protocol) or "stand" (the stand check)."""
    steps: list[Step] = []
    t = 0.0
    for name, full_s, quick_s, text, prompt in PROTOCOLS[kind]:
        length = float(quick_s if quick else full_s)
        steps.append(Step(t, "phase", name, text))
        if prompt is not None:
            if isinstance(prompt[0], tuple):  # alternating prompts
                a, b, every = prompt
                choices = [a, b]
            else:
                pname, ptext, every = prompt
                choices = [(pname, ptext)]
            k, pt = 0, t + every
            while pt < t + length - 0.5:
                pname, ptext = choices[k % len(choices)]
                steps.append(Step(pt, "prompt", pname, ptext))
                k += 1
                pt += every
            if len(choices) > 1 and k % len(choices):
                steps.pop()  # never end on a clench without its relax
        t += length
    steps.append(Step(t, "phase", "end", "Done, thank you."))
    return steps


def duration_s(steps: list[Step]) -> float:
    return steps[-1].t
