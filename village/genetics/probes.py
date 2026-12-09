"""The probes: what a villager is asked when its persona has to be read (rule 2: a persona is how it acts with its
current weights, so it is read from what it really says, never from a description).

Thirty lines another villager says to it, each on the full world card of such a moment and with the tools, the reply
begun as a `talk` call so that every probe is answered with a line (world.spoken). None is among the lines personas
are found on, judged on or held out for (OBS_LINES, TRAIN_LINES, HOLDOUT_LINES), so what is read here was never
tuned on.

The brief asks for probes "some of them village situations in world-card form". All thirty are: a villager never
speaks outside a tool call, and a persona read in plain chat turned out to say little about the village (phase 4).
"""
from ..world.spoken import PROBE_LINES, Spoken

PROBES = list(PROBE_LINES)
PROBE_TOKENS = 64
_FRAME = Spoken()


def read_persona(lm, prompts=PROBES, tokens=PROBE_TOKENS, batch=10, sample=None, seed=None):
    """A villager's persona as it actually acts: what it says back to the probes with its current bias. Greedy and in
    fixed batch shapes (three of ten world-card rows: thirty at once do not fit next to the orchestrator on the
    Qwen-family models, and ten is what the running village has room for), so the same weights always give the same lines. [(line said to it, its reply)]."""
    rows = [_FRAME.row(lm, p) for p in prompts]
    return [(p, _FRAME.said(lm, g)) for p, g in zip(prompts, lm.generate(rows, max_new=tokens, batch=batch, sample=sample, seed=seed))]
