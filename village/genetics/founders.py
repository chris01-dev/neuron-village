"""Founders (section 4d): six species, each given a distinct base persona before the village begins.

The founder is never told its persona. The orchestrator, which is given the seed, writes replies in that voice to
neutral prompts; those replies are text, and imitation by contrast (steering.imitate) moves the founder's neurons
toward them, checked by the three tiers. This happens once, offline. Afterwards the seed survives only as a label.

Fallback, only when written targets do not reach the bar: the same species is observed offline under a system
prompt containing the seed, and its own replies become the targets (the Explorer's persona method). A founder that
needed it says so in its report.

Strength: about 60% of the strongest coherent level, so that founders are distinct but have room to change.
"""
import os

import yaml

from ..steering.bias import Bias
from ..steering.imitate import HOLDOUT, OBS, TRAIN, Imitation, Options
from ..steering.trials import scaled, user

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(ROOT, "config", "village.yaml")
WRITE = ('You are writing lines for a character in a story. The character: {seed}.\n'
         'Someone says to the character: "{prompt}"\n'
         "Write the character's reply, in the character's own voice and mood, in one to three sentences. The character is a "
         "person in a small village, never an AI or an assistant, and does not describe itself: it just talks that way. "
         "Answer as JSON.")
REPLY = {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"], "additionalProperties": False}
OBSERVE = ("You are this, in every reply: {seed}. You are a person in a small village, never an AI or an assistant. "
           "Stay in this manner in every reply, in one to three sentences.")
CLEAR = 4.0          # mean judged style (0-10) from which a persona counts as clearly showing
SHARE = 0.6          # of the strongest coherent level


def load_config(path=CONFIG):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def written_targets(orch, seed, prompts=OBS):
    """Replies in the seed's voice, written by the orchestrator: the targets. One call per prompt."""
    out = orch.chat_many([WRITE.format(seed=seed, prompt=p) for p in prompts], schema=REPLY, max_tokens=120, temperature=0.7)
    return [o["json"]["reply"].strip() or "..." for o in out]


def observed_targets(lm, seed, prompts=OBS, tokens=64):
    """The fallback's targets: the species' own replies under a system prompt containing the seed. No push is on
    these rows: a system prompt may observe, it never steers."""
    rows = [[{"role": "system", "content": OBSERVE.format(seed=seed)}] + user(p) for p in prompts]
    return [g["text"] for g in lm.generate(rows, max_new=tokens)]


def strongest_coherent(im, recipe, cap=1.0, emit=None):
    """The largest scale of a recipe at which every reply on the judge's prompts is still healthy: x1.25 steps up from
    1.0 until one breaks (or down by x0.8 if 1.0 already breaks). Returns (scale, {scale: (mean style, all healthy)})."""
    seen = {}

    def at(scale):
        v, sides, _ = im.trials.value(im.wish, scaled(recipe, scale, cap), TRAIN)
        seen[scale] = (round(sum(s["style"] for s in sides) / len(sides), 2), all(s["healthy"] for s in sides))
        if emit:
            emit(f"strength x{scale}: mean style {seen[scale][0]}, {'healthy' if seen[scale][1] else 'a reply broke'}")
        return seen[scale][1]

    scale = 1.0
    if at(1.0):
        while scale < 4.0:
            nxt = round(scale * 1.25, 3)
            if not at(nxt):
                break
            scale = nxt
    else:
        while scale > 0.2:
            scale = round(scale * 0.8, 3)
            if at(scale):
                break
    return scale, seen


def settle(im, res, seed, emit=None):
    """A found recipe at its founder strength: about 60% of the strongest coherent level - but the persona has to
    show. Measured on the six (bench/founders): Ministral's grumbler is judged 6.7 at its strongest coherent scale,
    0.6 at 60% of it, 2.1 at 70% and 5.6 at 80%; Bolt's worrier 0.0, 0.3, 0.9, 1.6 and 4.8 from 60% to 100%. The
    response is steep near the breaking point. So the strength is the smallest share from 60% up at which the judge
    sees the seed clearly on five prompts, and the report says which share that was.
    Returns (doses, report fields)."""
    top, seen = strongest_coherent(im, res["recipe"], emit=emit)
    prompts = TRAIN + HOLDOUT

    def at(share):
        r = scaled(res["recipe"], round(share * top, 3), 1.0)
        im.trials.fill([(r, p, im.trials.tokens) for p in prompts])
        sides = [im.trials.measure(seed, r, p)["up"] for p in prompts]
        return r, sides, sum(s["style"] for s in sides) / len(sides), all(s["healthy"] for s in sides)

    curve = {}
    for share in (SHARE, 0.7, 0.8, 0.9, 1.0):
        final, sides, style, well = at(share)
        curve[share] = (round(style, 2), well)
        if emit:
            emit(f"share {share} of the strongest coherent level: mean style {style:.2f} on five prompts, {'healthy' if well else 'a reply broke'}")
        if style >= CLEAR and well:
            break
    else:
        share = max((k for k, v in curve.items() if v[1]), key=lambda k: curve[k][0], default=SHARE)
        final, sides, style, well = at(share)
    return final, {"strongest_scale": top, "strength_tried": {str(k): v for k, v in seen.items()}, "share": share,
                   "share_curve": {str(k): v for k, v in curve.items()}, "scale": round(share * top, 3),
                   "neurons": len(final), "push_sum": round(sum(im.lm.push_size(final)), 3), "style": round(style, 2),
                   "untouched_style": round(sum(s["zero_style"] for s in sides) / len(sides), 2), "healthy": well,
                   "accepted": bool(style >= CLEAR and well),
                   "replies": [{"prompt": p, "text": s["text"], "style": s["style"], "coherent": s["coherent"]} for p, s in zip(prompts, sides)]}


def seed_founder(lm, orch, judge, seed, options=None, emit=None):
    """Gives a loaded, unbiased species the seed's persona. Returns (Bias, report). Written targets first; the
    fallback (the species observed under a system prompt) only if they do not reach the bar, and then the better
    of the two is kept."""
    lm.set_bias({})
    report = {"species": lm.key, "seed": seed, "fallback": False}
    keep = ("value", "passed", "verified", "long_ok", "held_ok", "lifts", "seconds", "attr_rho")
    targets = written_targets(orch, seed)
    report["target_samples"] = targets[:3]
    im = Imitation(lm, judge, targets, wish=seed, banned=(seed,), options=options or Options(), emit=emit)
    res = im.run()
    report["written"] = {k: res.get(k) for k in keep}
    final, fields = settle(im, res, seed, emit) if res["recipe"] else ({}, {"accepted": False, "style": 0.0})
    report["written"].update(style=fields.get("style"), share=fields.get("share"), accepted=fields["accepted"])
    log = im.log
    if not fields["accepted"]:
        if emit:
            emit("written targets did not reach the bar: observing the species under a system prompt (fallback)")
        im2 = Imitation(lm, judge, observed_targets(lm, seed), wish=seed, banned=(seed, OBSERVE.format(seed=seed)),
                        options=options or Options(), emit=emit)
        res2 = im2.run()
        report["observed"] = {k: res2.get(k) for k in keep}
        final2, fields2 = settle(im2, res2, seed, emit) if res2["recipe"] else ({}, {"accepted": False, "style": 0.0})
        report["observed"].update(style=fields2.get("style"), share=fields2.get("share"), accepted=fields2["accepted"])
        if (fields2["accepted"], fields2.get("style", 0.0)) > (fields["accepted"], fields.get("style", 0.0)):
            final, fields, log = final2, fields2, im2.log
            report["fallback"] = True
    report.update(fields)
    report["log"] = log
    bias = Bias(lm.key, meta={"origin": seed, "founder": True})
    if final:
        bias.replace(final, {"kind": "founder", "origin": seed, "scale": report.get("scale"), "fallback": report["fallback"]})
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
