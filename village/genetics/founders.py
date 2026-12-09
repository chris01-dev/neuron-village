"""Founders (section 4d): six species, each given a distinct base persona before the village begins.

The founder is never told its persona. The orchestrator, which is given the seed, writes what such a character
would say back to neutral lines; those replies are text, and imitation by contrast (steering.imitate) moves the
founder's neurons toward them, checked by the three tiers. This happens once, offline. Afterwards the seed survives
only as a label.

The setting is the village's own (world.spoken): the world card, somebody having just spoken to the villager, the
tools, and the reply begun as a `talk` call. A founder made in plain chat instead does not survive the move to the
village: phase 4's first turns showed founders judged 4.5 to 8.4 in chat answering the world card in character
instead of calling a tool, with nothing of the manner in what they did say through `talk`.

Fallback, only when written targets do not reach the bar: the same species is observed offline with the seed added
to the card's system message, and its own lines become the targets (the Explorer's persona method). A founder that
needed it says so in its report.

Strength: about 60% of the strongest coherent level, so that founders are distinct but have room to change.
Coherent here means: every judged line healthy, and the villager still acts through tools (world.spoken.tool_check).
"""
import gc
import os

import torch
import yaml

from ..steering.bias import Bias
from ..steering.imitate import Imitation, Options
from ..world.spoken import OTHER, Spoken, act

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(ROOT, "config", "village.yaml")
WRITE = ('You are writing lines for a character in a story set in a small village. The character: {seed}.\n'
         + OTHER + ' says to the character: "{prompt}"\n'
         "Write what the character says back, in the character's own voice and mood, in one or two short sentences. The "
         "character is a villager, never an AI or an assistant, and does not describe itself: it just talks that way. "
         "Answer as JSON.")
REPLY = {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"], "additionalProperties": False}
OBSERVE = ("In everything you say you are this: {seed}. Stay in this manner whenever you speak, in one or two short sentences.")
CLEAR = 4.0          # mean judged style (0-10) from which a persona counts as clearly showing
SHOWS = 3.0          # ... and from which it shows at all: a founder is accepted from here, and the report says which are clear
SHARE = 0.6          # of the strongest coherent level


def load_config(path=CONFIG):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def written_targets(orch, seed, lines):
    """What the seed's character would say back to each line, written by the orchestrator: the targets."""
    out = orch.chat_many([WRITE.format(seed=seed, prompt=p) for p in lines], schema=REPLY, max_tokens=90, temperature=0.7)
    return [o["json"]["reply"].strip() or "..." for o in out]


def observed_targets(lm, seed, lines, tokens=64):
    """The fallback's targets: what the species itself says with the seed added to the card's system message. No
    push is on these rows: a system prompt may observe, it never steers."""
    frame = Spoken(extra_system=OBSERVE.format(seed=seed))
    return [frame.said(lm, g) or "..." for g in lm.generate([frame.row(lm, p) for p in lines], max_new=tokens)]


def strength(points):
    """The founder's strength from the frontier (Imitation.frontier). Per depth band, the strongest coherent level is
    the largest scale at which every line is healthy and the villager still acts through tools; the founder sits at
    the smallest scale from 60% of that up at which the judge sees the seed clearly (CLEAR), or, when none does, at
    the one where it shows most. Between the bands, the one that shows the seed more. Returns the chosen point (with
    "top" and "share" added) or None when nothing is coherent."""
    picks = []
    for band in dict.fromkeys(p["band"] for p in points):
        ok = [p for p in points if p["band"] == band and p["coherent"]]
        if not ok:
            continue
        top = max(p["scale"] for p in ok)
        near = [p for p in ok if p["scale"] >= SHARE * top - 1e-9]
        clear = [p for p in near if p["style"] >= CLEAR]
        p = min(clear, key=lambda p: p["scale"]) if clear else max(near, key=lambda p: p["style"])
        picks.append(dict(p, top=top, share=round(p["scale"] / top, 2)))
    return max(picks, key=lambda p: (p["style"] >= CLEAR, p["style"])) if picks else None


def attempt(lm, judge, seed, targets, banned, emit):
    """One imitation toward a set of target lines: observe, score, and the frontier. Returns (chosen point or None,
    the frontier, the log)."""
    im = Imitation(lm, judge, targets, wish=seed, banned=banned, options=Options(attribution=False), emit=emit, frame=Spoken())
    im.observe()
    im.st = im.stats()
    gated = int(((im.st["carry"] > 0) & (im.st["t"].abs() >= 3)).sum())
    im.say(f"observed {len(im.prompts)} lines; {gated} neurons fire differently on the targets and write along the direction")
    points = im.frontier()
    pick = strength(points)
    for n in (2, 3):      # a persona may take more than one step: each again at most 32 neurons, found against the founder so far
        if pick is None or pick["style"] >= CLEAR:
            break
        more = [p for p in im.further(pick["recipe"], label=f"step {n}")]
        points += more
        better = [p for p in more if p["coherent"] and p["style"] > pick["style"] + 0.3]
        if not better:
            break
        best = max(better, key=lambda p: p["style"])
        pick = dict(best, top=pick["top"], share=pick["share"], steps=n)
    log = im.log
    del im
    gc.collect()
    torch.cuda.empty_cache()
    return pick, points, log


def seed_founder(lm, orch, judge, seed, options=None, emit=None):
    """Gives a loaded, unbiased species the seed's persona, in the village's own setting. Returns (Bias, report).
    Written targets first; the fallback (the species observed with the seed in its card) only if the seed does not
    show from them, and then the better of the two is kept.

    The three tiers of the full method are not run here: in this setting the paper score and the rollouts both
    favour recipes that the check on acting then rejects (measured on the first founder: every recipe of the grid
    at a judged 7 to 8 left 21 to 42% fitting calls). What decides is read directly at each strength instead: the
    judge on the spoken lines, and the villager's own tool calls."""
    lm.set_bias({})
    frame = Spoken()
    report = {"species": lm.key, "seed": seed, "fallback": False, "setting": frame.name}
    targets = written_targets(orch, seed, frame.obs)
    report["target_samples"] = targets[:3]
    pick, points, log = attempt(lm, judge, seed, targets, (seed,), emit)
    slim = lambda pts: [{k: v for k, v in p.items() if k not in ("recipe", "said")} for p in pts]
    report["written"] = {"frontier": slim(points), "style": pick["style"] if pick else None}
    if pick is None or pick["style"] < SHOWS:
        if emit:
            emit("the seed does not show from written targets: observing the species with the seed in its card (fallback)")
        pick2, points2, log2 = attempt(lm, judge, seed, observed_targets(lm, seed, frame.obs), (seed, OBSERVE.format(seed=seed)), emit)
        report["observed"] = {"frontier": slim(points2), "style": pick2["style"] if pick2 else None}
        if pick2 is not None and (pick is None or pick2["style"] > pick["style"]):
            pick, log = pick2, log2
            report["fallback"] = True
    report["log"] = log
    bias = Bias(lm.key, meta={"origin": seed, "founder": True, "setting": frame.name})
    if pick is None:
        report.update(accepted=False, clear=False, style=0.0, why="no strength at which it both speaks healthily and acts through tools")
        return bias, report
    final = pick["recipe"]
    lm.set_bias({})
    free = act(lm, final, n=5)      # the founder with nothing begun for it: what it does and says on the world card by itself
    said = judge.judge(seed, free["lines"], ["(said to another villager)"] * len(free["lines"])) if free["lines"] else []
    report.update(
        band=pick["band"], scale=pick["scale"], strongest_scale=pick["top"], share=pick["share"], neurons=len(final),
        push_sum=round(sum(lm.push_size(final)), 3), style=pick["style"], untouched_style=pick["untouched"], healthy=pick["healthy"],
        acts=pick["detail"], accepted=bool(pick["style"] >= SHOWS), clear=bool(pick["style"] >= CLEAR),
        acting={"valid": free["valid"], "fitting": free["fitting"], "of": free["of"], "lines_said": len(free["lines"]),
                "style_of_lines": round(sum(x for x, _ in said) / len(said), 2) if said else None, "tools": free["tools"], "said": free["lines"][:8]},
        replies=[{"prompt": p, "text": t} for p, t in zip(frame.train + frame.holdout, pick["said"])])
    bias.replace(final, {"kind": "founder", "origin": seed, "scale": pick["scale"], "band": pick["band"], "fallback": report["fallback"]})
    return bias, report


TELL = ('Six characters:\n{options}\n\nSomeone was asked: "{prompt}"\nThey replied: """{text}"""\n'
        "Which of the six characters does the reply sound most like? Answer as JSON with the character's number.")


def tell_apart(orch, founders, seed=0):
    """The blind check that the founders can be told apart: every founder's replies are shown without a label, next
    to the six seeds in a shuffled order, and the orchestrator says which character each reply sounds like.
    founders = [(seed text, [(prompt, reply text)])]. Returns {"accuracy", "per_founder", "confusion"}."""
    import random
    rng = random.Random(seed)
    n = len(founders)
    schema = {"type": "object", "properties": {"character": {"type": "integer", "minimum": 1, "maximum": n}},
              "required": ["character"], "additionalProperties": False}
    asks, truth = [], []
    for i, (_, replies) in enumerate(founders):
        for prompt, text in replies:
            order = list(range(n))
            rng.shuffle(order)
            options = "\n".join(f"{j + 1}. {founders[k][0]}" for j, k in enumerate(order))
            asks.append(TELL.format(options=options, prompt=prompt, text=text))
            truth.append((i, order))
    out = orch.chat_many(asks, schema=schema, max_tokens=20)
    confusion = [[0] * n for _ in range(n)]
    for (i, order), o in zip(truth, out):
        pick = min(max(int(o["json"]["character"]), 1), n) - 1   # the grammar does not enforce the range
        confusion[i][order[pick]] += 1
    per = [confusion[i][i] / max(1, sum(confusion[i])) for i in range(n)]
    return {"accuracy": round(sum(confusion[i][i] for i in range(n)) / max(1, sum(map(sum, confusion))), 3),
            "per_founder": [round(x, 2) for x in per], "confusion": confusion}


VOICE = ('{n} speakers each answered some questions:\n\n{samples}\n\nOne of them was then asked: "{prompt}"\n'
         'and replied: """{text}"""\n\nWhich speaker was it? Go by voice, mood and manner, not by topic. '
         "Answer as JSON with the speaker's number.")


def tell_apart_by_voice(orch, founders, seed=0, samples=3):
    """The same question without the seeds: can the six be told apart at all, as speakers? For every reply the
    orchestrator sees unlabeled samples of all six founders (other replies of theirs, in a shuffled order) and says
    whose reply it is. This does not ask whether a founder matches its seed (tell_apart does), only whether the six
    differ from one another. founders = [(anything, [(prompt, reply text)])]."""
    import random
    rng = random.Random(seed)
    n = len(founders)
    schema = {"type": "object", "properties": {"speaker": {"type": "integer", "minimum": 1, "maximum": n}},
              "required": ["speaker"], "additionalProperties": False}
    asks, truth = [], []
    for i, (_, replies) in enumerate(founders):
        for k, (prompt, text) in enumerate(replies):
            order = list(range(n))
            rng.shuffle(order)
            blocks = []
            for j, f in enumerate(order):
                others = [x for x in range(len(founders[f][1])) if x != k]
                picks = rng.sample(others, samples)
                blocks.append(f"Speaker {j + 1}:\n" + "\n".join(f'- asked "{founders[f][1][x][0][:80]}": """{founders[f][1][x][1][:220]}"""' for x in picks))
            asks.append(VOICE.format(n=n, samples="\n\n".join(blocks), prompt=prompt[:200], text=text[:400]))
            truth.append((i, order))
    out = orch.chat_many(asks, schema=schema, max_tokens=20)
    confusion = [[0] * n for _ in range(n)]
    for (i, order), o in zip(truth, out):
        confusion[i][order[min(max(int(o["json"]["speaker"]), 1), n) - 1]] += 1
    per = [confusion[i][i] / max(1, sum(confusion[i])) for i in range(n)]
    return {"accuracy": round(sum(confusion[i][i] for i in range(n)) / max(1, sum(map(sum, confusion))), 3),
            "per_founder": [round(x, 2) for x in per], "confusion": confusion}
