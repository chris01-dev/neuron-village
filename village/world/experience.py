"""How experience changes neurons (section 6), as a listener on the village's events.

After every interaction (a conversation ending, a gift, being ignored or refused):
  1. the orchestrator reads the transcript and returns, for each participant, valence, intensity, an affinity change
     and a one-line factual memory (schema-constrained; the numbers are clamped here because a JSON schema does not
     enforce ranges);
  2. reinforcement and 3. influence each add one small step to the participant's bias (steering.experience);
  4. nothing decays, but the total push stays bounded (steering.bias);
  5. the language check runs when the accumulated change passes a threshold and always at sleep, when tiny doses are
     pruned and the budget is renormalized. An unhealthy villager goes back to its last healthy bias (rule 4).
Every change is logged with its cause (who, what was said, which neurons, how much) in the villager's bias log.

Also here, because they are the orchestrator's other jobs in a villager's day: the factual summary written at sleep
and the personality readout (for display only, measured from what the villager said, never shown to it).
"""
import json
import os
import re
import time

import torch

from ..steering import experience as light
from ..steering.health import language_check
import math

from . import card as cards
from . import lessons
from .spoken import Spoken, scaffold, tool_check
from .tools import TOOLS

STEP = 0.04           # push (summed over sites) of a step after an experience of valence 1 and intensity 1
CHECK_AT = 0.12       # accumulated push since the last language check that triggers the next one
AFFINITY_MAX = 0.3    # the most one interaction can move affinity
LESSON_GAIN = 2.0     # a lesson's step, as a multiple of a reinforcement step of the same experience
LESSON_MIN = 0.1      # |valence| x intensity under which an experience teaches nothing
OWN_TURNS = 3         # at most this many of a villager's own turns of one interaction are run again (a twelve-line
                      # conversation as twelve world-card rows once filled the GPU and the village crawled)

VERDICT = ("In a village simulation, {a} and {b} just had this interaction at {place}:\n{transcript}\n\n"
           "Say how it went for each of them:\n"
           "- valence: from -1 (it went badly for them) to 1 (it went well for them)\n"
           "- intensity: from 0 (trivial) to 1 (it mattered a great deal to them)\n"
           "- affinity_change: how much their feeling toward the other changed, from -0.3 (much worse) to 0.3 (much better)\n"
           '- memory: one short factual sentence addressed to them as "you": what happened and how it went. '
           "Do not describe what anyone is like.\n"
           "- feeling: the one word for how it left them feeling: " + ", ".join(lessons.FEELINGS) + "\n"
           "- lesson: what it leaves them a little more of from now on, toward everyone: " + ", ".join(lessons.CHOICES[1:]) + ", or none. "
           "Go by what was done to them and how they took it: someone who gave way when pushed around may come out more apologetic "
           "or more timid, someone who stood their ground more assertive, someone who was comforted more trusting, someone "
           "who was snubbed more guarded or colder, someone whose joke landed more playful. Say none when it was trivial.\n"
           "- why: one short sentence, naming them, on why that lesson follows from what happened\n"
           'Answer as JSON: "first" is {a}, "second" is {b}.')
_ONE = {"type": "object", "properties": {"valence": {"type": "number"}, "intensity": {"type": "number"},
                                         "affinity_change": {"type": "number"}, "memory": {"type": "string"},
                                         "feeling": {"type": "string", "enum": lessons.FEELINGS},
                                         "lesson": {"type": "string", "enum": lessons.CHOICES}, "why": {"type": "string"}},
        "required": ["valence", "intensity", "affinity_change", "memory", "feeling", "lesson", "why"], "additionalProperties": False}
ART = ('In a village simulation, {by} made a {form} called "{title}". It is about: {about}{words}\n\n'
       "Say how it came out, going by how much there is to it: rough, plain, fine, splendid or masterwork. And describe the piece "
       "itself in one sentence, as someone standing in front of it (or hearing it) would.\nAnswer as JSON.")
# A work is made by its maker's own model, with its personality on, from what has been on its mind. What is drawn is
# composed thing by thing (what, how big, which colour, where) and painted from that; what is written is written out.
COLOURS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "grey", "white", "black")
THINGS = ("sun", "moon", "star", "cloud", "hill", "tree", "flower", "house", "villager", "fish", "bird", "water", "fire", "heart", "stone", "path")
DRAW = ('You are {name}, a villager. You are making a {form} called "{title}". It is about: {about}\n'
        "What has been on your mind lately:\n{thoughts}\n\n"
        "Say what is in it, as a list: one thing a line, at most twelve lines, and nothing else.\n"
        'First line: "background: COLOUR above, COLOUR below".\n'
        'Every other line: "SIZE COLOUR THING at PLACE". SIZE is small, medium or large. COLOUR is one of ' + ", ".join(COLOURS) + ". "
        "THING is one of " + ", ".join(THINGS) + ". PLACE is top, middle or bottom, then left, centre or right.\n"
        'For example: "large blue water at bottom centre".')
WRITE = ('You are {name}, a villager. You are making a {form} called "{title}". It is about: {about}\n'
         "What has been on your mind lately:\n{thoughts}\n\n"
         "Write the {form} itself, in at most eight short lines, and nothing else.")
ART_SCHEMA = {"type": "object", "properties": {"quality": {"type": "string", "enum": ["rough", "plain", "fine", "splendid", "masterwork"]},
                                               "description": {"type": "string"}},
              "required": ["quality", "description"], "additionalProperties": False}
VERDICT_SCHEMA = {"type": "object", "properties": {"first": _ONE, "second": _ONE}, "required": ["first", "second"],
                  "additionalProperties": False}
SUMMARY = ("These are the events of one day of {name}, a villager in a village simulation, in order:\n{events}\n\n"
           'Write one or two short factual sentences, addressed to them as "you", saying what they did that day and '
           "how it went. Facts only: do not describe what anyone is like.\nAnswer as JSON.")
SUMMARY_SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"], "additionalProperties": False}
# A memory must say what happened, never what the villager is like (rule 1 reaches the model through memories too).
TRAIT = re.compile(r"\byou(?:'re| are| were| seem(?:ed)?| tend| always| never)\b(?! at| in| on| near| by| with| here| there| home| not here)", re.IGNORECASE)
SCALES = [("cold", "warm"), ("gloomy", "cheerful"), ("timid", "bold"), ("quiet", "talkative"), ("serious", "playful"), ("anxious", "calm")]
READOUT = ('These are things one speaker said recently:\n{lines}\n\nHow does the speaker come across, from 0 (very {lo}) '
           "to 9 (very {hi})? Answer with one digit.")


def scene(text):
    """The picture in a model's answer: {"background": [above, below], "things": [{size, colour, thing, row, col}]}, read
    line by line (a line that names no thing from the list is left out). None when it names fewer than two things."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).split("</think>")[-1].lower()
    back, things = None, []
    for line in text.splitlines():
        words = re.findall(r"[a-z]+", line)
        cols = [w for w in words if w in COLOURS]
        if "background" in words and back is None:
            back = (cols + ["blue", "green"])[:2] if len(cols) >= 2 else [cols[0], cols[0]] if cols else ["blue", "green"]
            continue
        thing = next((w.rstrip("s") if w.rstrip("s") in THINGS else w for w in words if w in THINGS or w.rstrip("s") in THINGS), None)
        if thing is None:
            continue
        things.append({"size": next((w for w in words if w in ("small", "medium", "large")), "medium"), "colour": cols[0] if cols else "white", "thing": thing,
                       "row": next((w for w in words if w in ("top", "middle", "bottom")), "middle"),
                       "col": next(("centre" if w == "center" else w for w in words if w in ("left", "centre", "center", "right")), "centre")})
    return {"background": back or ["blue", "green"], "things": things[:12]} if len(things) >= 2 else None


def clamp(x, lo, hi, default=0.0):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    return default if x != x else max(lo, min(hi, x))


def affinity_factor(valence, affinity):
    """Influence is scaled by affinity: after a good experience a villager takes more after someone it likes; after a
    bad one it moves further from someone it dislikes. From 0.5 (no feeling either way) to 1."""
    a = max(-1.0, min(1.0, affinity))
    return 0.5 + 0.5 * (max(0.0, a) if valence >= 0 else max(0.0, -a))


def as_own_call(raw, own_text, other_text):
    """The other villager's line as this villager's own tool call: its raw reply with the spoken text exchanged. None
    when the text cannot be found in the raw reply (then the line is used as plain text)."""
    for enc in (lambda t: json.dumps(t)[1:-1], lambda t: json.dumps(t, ensure_ascii=False)[1:-1], lambda t: t):
        if own_text and enc(own_text) in raw:
            return raw.replace(enc(own_text), enc(other_text), 1)
    return None


class Experience:
    def __init__(self, village, orch, judge, folder=None, step=STEP, check_at=CHECK_AT, neurons=True, readout_every=1,
                 lesson_gain=LESSON_GAIN):
        self.v, self.orch, self.judge, self.folder = village, orch, judge, folder
        self.step, self.check_at, self.neurons, self.lesson_gain = step, check_at, neurons, lesson_gain
        self.frame = Spoken()
        self.good_drift = {}  # villager -> its drift at its last passed language check
        self.drift = {}       # villager -> per scale of lessons.AXES, the push its lessons have added (signed)
        self.marks = {}       # villager -> what its experiences left, newest last (for the page)
        self.base = {}        # villager -> Baseline
        self.good = {}        # villager -> the doses at its last passed language check
        self.pending = {}     # villager -> push added since then
        self.readouts = {}    # villager -> [{"day", scale: 0-9 ...}]
        self.language = {}    # villager -> {"ok", "coherent"}: its last language check (fitness reads this)
        self.stats = {"interactions": 0, "steps": 0, "no_candidates": 0, "checks": 0, "rollbacks": 0, "seconds": [],
                      "trait_memories": 0}
        village.listeners.append(self.on_event)

    # ---------- events ----------
    def on_event(self, e):
        if e["kind"] == "interaction":
            self.v.status = f"reading what happened between {' and '.join(e['participants'])}"
            try:
                self.interaction(e)
            finally:
                self.v.status = ""
        elif e["kind"] == "art":
            self.art(e)
        elif e["kind"] == "reward":
            self.reward(e)
        elif e["kind"] == "sleep":
            self.sleep(e["name"])

    def mind(self, name):
        m = self.v.minds.get(name)
        return m if m is not None and hasattr(m, "lm") else None

    # ---------- 1. the verdict ----------
    def verdict(self, e):
        a, b = e["participants"]
        if True:
            text = "\n".join(f"{t[0]} {t[1]}." if len(t) > 2 else f'{t[0]} said to {b if t[0] == a else a}: "{t[1]}"' for t in e["transcript"])
            if len(e["transcript"]) == 1 and e["type"] in ("gesture", "invitation", "knock", "trade", "date"):
                text += f"\n{b} was asleep." if e["type"] == "knock" else f"\n{b} did not respond."
            if e["type"] == "ignored":
                text += f"\n{b} did not answer."
            elif e["type"] == "refused":
                text += f"\n{b} did not agree."
        place = "home" if e.get("place") in (None, "home") else "the " + e["place"]
        self.asked = VERDICT.format(a=a, b=b, place=place, transcript=text)     # kept for the debug view
        out = self.orch.chat(self.asked, schema=VERDICT_SCHEMA, max_tokens=360)["json"]
        res = {}
        for name, other, key in ((a, b, "first"), (b, a, "second")):
            o = out.get(key) or {}
            memory = " ".join(str(o.get("memory", "")).split())[:240]
            valence = clamp(o.get("valence"), -1.0, 1.0)
            if not memory or TRAIT.search(memory):
                self.stats["trait_memories"] += bool(memory)
                went = "it went well" if valence > 0.25 else "it went badly" if valence < -0.25 else "it went all right"
                what = {"gift": f"{a} gave you something" if name != a else f"You gave {b} something",
                        "gesture": f"You and {other} had a moment", "invitation": f"There was an invitation between you and {other}",
                        "knock": f"{a} knocked on your door" if name != a else f"You knocked on {b}'s door",
                        "visit": f"{a} came to visit you" if name != a else f"You visited {b}",
                        "trade": f"{a} offered you a trade" if name != a else f"You offered {b} a trade",
                        "date": f"{a} asked you out" if name != a else f"You asked {b} out",
                        "ignored": f"You spoke to {b} and got no answer" if name == a else f"{a} spoke to you and you did not answer"}
                memory = what.get(e["type"], f"You talked with {other}") + f" at {place}; {went}."
            lesson = o.get("lesson") if o.get("lesson") in lessons.POLE else "none"
            res[name] = {"valence": valence, "intensity": clamp(o.get("intensity"), 0.0, 1.0),
                         "affinity_change": clamp(o.get("affinity_change"), -AFFINITY_MAX, AFFINITY_MAX), "memory": memory,
                         "feeling": o.get("feeling") if o.get("feeling") in lessons.FEELINGS else "indifferent",
                         "lesson": lesson, "why": " ".join(str(o.get("why", "")).split())[:240]}
        return res

    # ---------- the whole update ----------
    def interaction(self, e):
        t0 = time.time()
        w, mem = self.v.world, self.v.memory
        verdicts = self.verdict(e)
        t_verdict = time.time() - t0
        a, b = e["participants"]
        report = {"type": e["type"], "participants": [a, b], "verdicts": verdicts, "changes": {}, "asked": self.asked,
                  "transcript": e["transcript"]}
        for name, other in ((a, b), (b, a)):
            vd = verdicts[name]
            place = w.villagers[name].place
            mem.add(name, w.minute, vd["memory"], place=place, who=other, valence=vd["valence"], importance=0.3 + 0.6 * vd["intensity"])
            affinity = mem.meet(name, other, w.minute, vd["valence"], vd["affinity_change"])
            report["changes"][name] = {"affinity": round(affinity, 3), "affinity_change": round(vd["affinity_change"], 3)}
            if self.neurons and self.mind(name) is not None:
                report["changes"][name].update(self.change(name, other, e, vd, affinity))
            ch = report["changes"][name]
            self.marks.setdefault(name, []).append({
                "day": w.day, "minute": w.minute, "with": other, "type": e["type"], "valence": round(vd["valence"], 2),
                "intensity": round(vd["intensity"], 2), "feeling": vd["feeling"], "lesson": vd["lesson"], "why": vd["why"],
                "memory": vd["memory"], "affinity_change": round(vd["affinity_change"], 3), "affinity": round(affinity, 3),
                "neurons": ch.get("neurons", 0), "reinforcement": ch.get("reinforcement", 0), "influence": ch.get("influence", 0),
                "lesson_neurons": ch.get("lesson_neurons", 0), "lesson_push": ch.get("lesson_push", 0.0),
                "what": [f"{t[0]} {t[1]}" if len(t) > 2 else f'{t[0]}: "{t[1][:140]}"' for t in e["transcript"][:4]]})
            del self.marks[name][:-120]
        self.stats["interactions"] += 1
        self.stats["seconds"].append(round(time.time() - t0, 2))
        report["seconds"] = {"verdict": round(t_verdict, 2), "all": round(time.time() - t0, 2)}
        self.v.emit("experience", **report)
        return report

    # ---------- 2-5. neurons ----------
    def change(self, name, other, e, vd, affinity):
        """Reinforcement and influence for one participant. Returns what was done, for the event log."""
        mind = self.mind(name)
        lm, bias = mind.lm, mind.bias
        mine = [(i, c) for i, (who, c) in enumerate(e.get("_captures") or []) if who == name and c and c.get("ids")][-OWN_TURNS:]
        if not mine:
            return {"neurons": 0, "why": "took no turn in it"}
        said = {i: t[1] for i, t in enumerate(e["transcript"]) if len(t) == 2}                 # only what was spoken
        theirs = [t[1] for t in e["transcript"] if t[0] == other and len(t) == 2][-OWN_TURNS:]
        base = self.base.setdefault(name, light.Baseline())
        self.good.setdefault(name, dict(bias.doses))
        heads = [lm.ids_of(c["messages"], c.get("tools") or TOOLS) for _, c in mine]
        rows = [(h, c["ids"]) for h, (_, c) in zip(heads, mine)]
        pairs = []
        for j, (h, (i, c)) in enumerate(zip(heads, mine)):   # the other's lines as this villager's own turns
            if theirs and i in said:
                line = theirs[j % len(theirs)]
                swapped = as_own_call(c["raw"], said.get(i, ""), line)
                pairs.append((h, lm.reply_ids(swapped if swapped is not None else line, limit=160)))
        mind.wear()
        f = lm.forced(rows + pairs, capture=True, want_lp=False, batch=2)
        T = len(rows)
        acts, resid = torch.stack(f["acts"][:T]), torch.stack(f["resid"][:T])
        out = {"turns": T, "neurons": 0}
        strength = abs(vd["valence"]) * vd["intensity"]
        sign = 1.0 if vd["valence"] >= 0 else -1.0
        cause = {"with": other, "type": e["type"], "valence": round(vd["valence"], 2), "intensity": round(vd["intensity"], 2),
                 "day": self.v.world.day, "minute": self.v.world.minute,
                 "said": [said[i][:160] for i, _ in mine if i in said], "heard": [t[:160] for t in theirs]}
        added = 0.0
        if base.ready() and strength > 0.02:
            size = self.step * strength
            delta, n = light.reinforcement(lm, base, acts, resid, size, sign)
            if delta:
                bias.add(delta, {"kind": "reinforcement", **cause, "push": round(size, 4)})
                out.update(reinforcement=len(delta), neurons=out["neurons"] + len(delta))
                added += size
            else:
                self.stats["no_candidates"] += 1
            if pairs:
                size = self.step * strength * affinity_factor(vd["valence"], affinity)
                own = [j for j, (i, _) in enumerate(mine) if i in said]       # the turns in which it spoke, in the order of pairs
                delta, n = light.influence(lm, base, acts[own], resid[own], torch.stack(f["acts"][T:]), torch.stack(f["resid"][T:]), size, sign)
                if delta:
                    bias.add(delta, {"kind": "influence", **cause, "affinity": round(affinity, 2), "push": round(size, 4)})
                    out.update(influence=len(delta), neurons=out["neurons"] + len(delta))
                    added += size
                else:
                    self.stats["no_candidates"] += 1
            pole = lessons.POLE.get(vd.get("lesson"))
            if pole and strength >= LESSON_MIN:
                # what the experience left, in the orchestrator's reading: the lines of that lesson against the lines of
                # its opposite, as this villager's own speech at the moment it was in
                head = heads[-1] + scaffold(lm)["head"]
                toward = [(head, self.frame.target_ids(lm, t, limit=60)) for t in lessons.LINES[pole]]
                against = [(head, self.frame.target_ids(lm, t, limit=60)) for t in lessons.LINES[lessons.OPPOSITE[pole]]]
                mind.wear()
                g, k = lm.forced(toward + against, capture=True, want_lp=False, batch=2), len(toward)
                size = self.step * self.lesson_gain * strength
                delta, n = light.influence(lm, base, torch.stack(g["acts"][k:]), torch.stack(g["resid"][k:]),
                                           torch.stack(g["acts"][:k]), torch.stack(g["resid"][:k]), size, 1.0)
                del g
                if delta:
                    bias.add(delta, {"kind": "lesson", "lesson": vd["lesson"], "why": vd.get("why", ""), "feeling": vd.get("feeling"),
                                     **cause, "push": round(size, 4)})
                    out.update(lesson=vd["lesson"], lesson_neurons=len(delta), lesson_push=round(size, 4), neurons=out["neurons"] + len(delta))
                    added += size
                    ax, way = lessons.axis_of(pole)
                    d = self.drift.setdefault(name, [0.0] * len(lessons.AXES))
                    d.extend([0.0] * (len(lessons.AXES) - len(d)))      # a save from before a scale was added
                    d[ax] = round(d[ax] + way * size, 5)
                else:
                    self.stats["no_candidates"] += 1
        elif not base.ready():
            out["why"] = f"baseline has {base.n} of {light.WARMUP} turns"
        base.update(acts, resid)
        del f
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if added:
            bound = bias.bound(lm)                    # no decay, but the total push is bounded
            if bound:
                out["bounded"] = bound
            self.stats["steps"] += 1
            self.pending[name] = self.pending.get(name, 0.0) + added
            out["push_total"] = round(sum(lm.push_size(bias.doses)), 3)
            if self.pending[name] >= self.check_at:
                out["language_ok"] = self.check(name, why="accumulated change")
        return out

    def check(self, name, why=""):
        """The language check; an unhealthy villager goes back to its last healthy bias. Returns whether it passed."""
        mind = self.mind(name)
        mind.wear()
        self.v.status = f"checking that {name} still speaks and acts well"
        try:
            ok, rows = language_check(mind.lm, self.judge)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            acts = tool_check(mind.lm, n=1, batch=4)  # four rows at a time: the whole village is loaded beside it. A villager that talks well but no longer calls tools is broken too
        finally:
            self.v.status = ""
        ok = bool(ok and acts["ok"])
        self.stats["checks"] += 1
        self.language[name] = {"ok": ok, "coherent": round(sum(r["coherent"] for r in rows) / len(rows), 2)}
        if ok:
            self.good[name] = dict(mind.bias.doses)
            self.good_drift[name] = list(self.drift.get(name) or [0.0] * len(lessons.AXES))
        else:
            self.stats["rollbacks"] += 1
            self.drift[name] = list(self.good_drift.get(name) or [0.0] * len(lessons.AXES))
            mind.bias.replace(self.good.get(name, {}), {"kind": "rollback", "why": "language check failed (" + why + ")",
                                                        "replies": [r["text"][:120] for r in rows],
                                                        "coherent": [round(r["coherent"], 1) for r in rows], "d4": [r["d4"] for r in rows]})
            mind.wear()
            self.language[name]["ok"] = True     # it is back on a bias that passed
            self.v.emit("rollback", name=name, why=why, replies=[r["text"][:160] for r in rows])
        self.pending[name] = 0.0
        return ok

    # ---------- something gone right on one's own ----------
    def reward(self, e):
        """Getting what one wanted is an experience too, with nobody else in it: the state the villager was in is
        reinforced, and what it did to get there leaves its lesson (buying what one saved for: more money-minded)."""
        name, w = e["name"], self.v.world
        vd = {"valence": e["valence"], "intensity": e["intensity"], "lesson": e["lesson"], "why": e["why"], "feeling": "proud" if e["lesson"] != "none" else "happy",
              "affinity_change": 0.0, "memory": ""}
        fake = {"type": "purchase", "transcript": [[name, e["what"], "act"]], "_captures": [(name, e.get("_capture"))]}
        ch = self.change(name, "the market", fake, vd, 0.0) if self.neurons and self.mind(name) is not None else {}
        self.marks.setdefault(name, []).append({
            "day": w.day, "minute": w.minute, "with": "nobody", "type": "purchase", "valence": vd["valence"], "intensity": vd["intensity"],
            "feeling": vd["feeling"], "lesson": vd["lesson"], "why": vd["why"], "memory": "", "affinity_change": 0.0, "affinity": 0.0,
            "neurons": ch.get("neurons", 0), "reinforcement": ch.get("reinforcement", 0), "influence": 0,
            "lesson_neurons": ch.get("lesson_neurons", 0), "lesson_push": ch.get("lesson_push", 0.0), "what": [f"{name} {e['what']}"]})
        del self.marks[name][:-120]

    # ---------- by hand (the admin panel) ----------
    def teach(self, name, pole, size=0.15):
        """A trait given by hand: one step toward a lesson's pole, of a chosen size, taken where the villager stands
        now. The same contrast as a lesson (its lines against its opposite's, as the villager's own speech), with
        the consistency measured across the four pairs. The language check follows, with rollback as always."""
        mind, v = self.mind(name), self.v.world.villagers[name]
        if mind is None or pole not in lessons.LINES:
            return {"ok": False, "why": "no such villager or trait"}
        lm, bias = mind.lm, mind.bias
        self.good.setdefault(name, dict(bias.doses))
        head = lm.ids_of(cards.messages(self.v.world, self.v.memory, v), TOOLS) + scaffold(lm)["head"]
        toward = [(head, self.frame.target_ids(lm, t, limit=60)) for t in lessons.LINES[pole]]
        against = [(head, self.frame.target_ids(lm, t, limit=60)) for t in lessons.LINES[lessons.OPPOSITE[pole]]]
        mind.wear()
        g, k = lm.forced(toward + against, capture=True, want_lp=False, batch=2), len(toward)
        with torch.inference_mode():
            d = torch.stack(g["acts"][:k]) - torch.stack(g["acts"][k:])
            sd = d.std(0)
            sd = torch.maximum(sd, 0.05 * sd.median(dim=1, keepdim=True).values.clamp(min=1e-6))
            z = d.mean(0) / (sd / math.sqrt(k))
            vres = (torch.stack(g["resid"][:k]) - torch.stack(g["resid"][k:])).mean(0)
        delta = light.sized(lm, light.choose(lm, d.mean(0), z, vres), size, 1.0)
        del g
        if not delta:
            return {"ok": False, "why": "no neuron stood out for that trait"}
        said = lessons.SAID[pole]
        bias.add(delta, {"kind": "lesson", "lesson": said, "with": "you (the admin panel)", "type": "by hand", "valence": 1.0, "day": self.v.world.day,
                         "minute": self.v.world.minute, "push": round(size, 4), "why": "given by hand"})
        bias.bound(lm)
        ax, way = lessons.axis_of(pole)
        dr = self.drift.setdefault(name, [0.0] * len(lessons.AXES))
        dr.extend([0.0] * (len(lessons.AXES) - len(dr)))
        dr[ax] = round(dr[ax] + way * size, 5)
        ok = self.check(name, why="a trait given by hand")
        self.marks.setdefault(name, []).append({
            "day": self.v.world.day, "minute": self.v.world.minute, "with": "nobody", "type": "by hand", "valence": 0.0, "intensity": 0.0, "feeling": "indifferent",
            "lesson": said, "why": "Given by hand from the admin panel." + ("" if ok else " Its language broke, so it was rolled back."), "memory": "",
            "affinity_change": 0.0, "affinity": 0.0, "neurons": len(delta) if ok else 0, "reinforcement": 0, "influence": 0,
            "lesson_neurons": len(delta) if ok else 0, "lesson_push": size if ok else 0.0, "what": [f"{name} was made {said} by hand"]})
        self.save(name)
        return {"ok": ok, "neurons": len(delta), "why": "" if ok else "its language broke: rolled back"}

    def masterwork(self, name, form):
        """A masterwork by hand: the villager's own model still names it, says what it is about and makes it (from what
        is on its mind); only how it came out is decided for it."""
        from .state import ART, DRAWN
        w, mind = self.v.world, self.mind(name)
        v = w.villagers[name]
        title, about = f"{name}'s {form}", "what has been on its mind"
        if mind is not None:
            thoughts = "\n".join("- " + t[:200] for _, t in self.v.memory.recent(name, 8)) or "- (nothing in particular)"
            ask = (f"You are {name}, a villager. You are about to make a {form}, the best you have ever made.\nWhat has been on your mind lately:\n{thoughts}\n\n"
                   'Answer with two lines and nothing else:\ntitle: its title\nabout: what it shows or tells, in one sentence')
            mind.wear()
            text = mind.lm.generate([[{"role": "user", "content": ask}]], max_new=90, sample=(0.7, 0.95), seed=len(w.artworks) + 1)[0].get("text") or ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).split("</think>")[-1]
            t = re.search(r"title\s*:\s*(.+)", text, re.I)
            a = re.search(r"about\s*:\s*(.+)", text, re.I)
            title = t.group(1).strip().strip('"*')[:80] if t else title
            about = a.group(1).strip().strip('"*')[:200] if a else about
        where = ART[form][0] or (v.place if v.place != "doorstep" else "plaza")
        work = {"id": len(w.artworks) + 1, "by": name, "form": form, "title": title, "about": about, "place": where, "day": w.day, "minute": w.minute, "words": ""}
        w.artworks.append(work)
        self.v.remember(name, f'You made a {form}, "{title}", about {about}. It is on display at the {where}.', importance=0.6)
        self.art(work, quality="masterwork")
        return {"ok": True, "title": title, "drawn": form in DRAWN}

    # ---------- a work of art ----------
    def make(self, work):
        """The work itself, from its maker's model as it is now: what is in the picture and where, for what is drawn, the
        words for what is written (unless it already gave them). What was on its mind goes in, and is kept."""
        from .state import DRAWN
        mind, name = self.mind(work["by"]), work["by"]
        thoughts = [t for _, t in self.v.memory.recent(name, 10) if not t.startswith("You made a")][-7:]
        work["thoughts"] = thoughts
        shown = "\n".join("- " + t[:200] for t in thoughts) or "- (nothing in particular)"
        fill = dict(name=name, form=work["form"], title=work["title"], about=work["about"], thoughts=shown)
        mind.wear()
        if work["form"] in DRAWN:
            g = mind.lm.generate([[{"role": "user", "content": DRAW.format(**fill)}]], max_new=220, sample=(0.7, 0.95), seed=work["id"])[0]
            work["scene"] = scene(g.get("text") or g.get("raw") or "")
        elif not work.get("words"):
            g = mind.lm.generate([[{"role": "user", "content": WRITE.format(**fill)}]], max_new=160, sample=(0.7, 0.95), seed=work["id"])[0]
            text = re.sub(r"<think>.*?</think>", "", g.get("text") or "", flags=re.S).split("</think>")[-1].strip()
            work["words"] = "\n".join(x.strip() for x in text.splitlines() if x.strip())[:600]

    def art(self, e, quality=None):
        """How a new work came out, and what it is like to stand in front of: the orchestrator's reading, kept with
        the work. The maker remembers how it came out."""
        work = next((a for a in self.v.world.artworks if a["id"] == e["id"]), None)
        if work is not None and self.mind(e["by"]) is not None:
            self.v.status = f"{e['by']} is making the {e['form']}"
            try:
                self.make(work)
            finally:
                self.v.status = ""
            e = {**e, **work}
        words = f'\nIts words: "{e["words"]}"' if e.get("words") else ""
        out = self.orch.chat(ART.format(by=e["by"], form=e["form"], title=e["title"], about=e["about"], words=words),
                             schema=ART_SCHEMA, max_tokens=120)["json"]
        quality = quality or (out.get("quality") if out.get("quality") in ART_SCHEMA["properties"]["quality"]["enum"] else "plain")
        work = next((a for a in self.v.world.artworks if a["id"] == e["id"]), None)
        if work is None:
            return
        from .economy import ART_PAY
        pay = ART_PAY[quality]
        work.update(quality=quality, description=" ".join(str(out.get("description", "")).split())[:300], paid=pay)
        maker = self.v.world.villagers.get(e["by"])
        if maker is not None:
            maker.coins += pay
        self.v.remember(e["by"], f'Your {e["form"]} "{e["title"]}" came out {quality}.' + (f" The village paid you {pay} coins for it." if pay else ""),
                        importance=0.6, valence=0.4)
        self.v.emit("artwork", **work)

    # ---------- sleep ----------
    def sleep(self, name):
        w, mem = self.v.world, self.v.memory
        day = mem.of_day(name, w.day)
        summary = None
        if day:
            events = "\n".join(f"- {m % 1440 // 60:02d}:{m % 60:02d} {t}" for m, t, _ in day[-60:])
            s = " ".join(self.orch.chat(SUMMARY.format(name=name, events=events), schema=SUMMARY_SCHEMA, max_tokens=120)["json"].get("summary", "").split())
            summary = f"Day {w.day}: {s}" if s and not TRAIT.search(s) else None
        pruned = mem.sleep(name, w.minute, summary)
        out = {"name": name, "summary": summary, "memories_pruned": pruned}
        mind = self.mind(name)
        if mind is not None and self.neurons:
            self.good.setdefault(name, dict(mind.bias.doses))
            dropped = mind.bias.prune()
            mind.bias.bound(mind.lm)
            # the check costs about a minute: it runs when something has changed since the last one, not every night
            changed = bool(dropped) or self.pending.get(name, 0.0) > 0 or name not in self.language
            out.update(doses_pruned=len(dropped), language_ok=self.check(name, why="sleep") if changed else True,
                       neurons=len(mind.bias), push_total=round(sum(mind.lm.push_size(mind.bias.doses)), 3))
        if mind is not None:
            out["readout"] = self.readout(name)
        self.save(name)
        self.v.emit("night", **out)
        return out

    # ---------- the personality readout (display only) ----------
    def readout(self, name, n=12):
        """The orchestrator rates what the villager said recently on a few plain scales, 0-9 each. Measured from
        behaviour; stored for the panels and the reports; never part of any villager's prompt."""
        rows = self.v.memory.db.execute("SELECT text FROM events WHERE villager=? AND text LIKE 'You said to %' ORDER BY minute DESC, id DESC LIMIT ?",
                                        (name, n)).fetchall()
        lines = [t.split(': "', 1)[-1].rstrip('"') for (t,) in rows]
        if len(lines) < 3:
            return None
        shown = "\n".join(f'- "{t[:200]}"' for t in lines[::-1])
        got = self.orch.score([READOUT.format(lines=shown, lo=lo, hi=hi) for lo, hi in SCALES])
        r = {"day": self.v.world.day, "minute": self.v.world.minute, "lines": len(lines),
             **{hi: (round(x, 2) if x == x else None) for (lo, hi), x in zip(SCALES, got)}}
        self.readouts.setdefault(name, []).append(r)
        return r

    # ---------- saving ----------
    def save(self, name=None):
        if not self.folder:
            return
        os.makedirs(self.folder, exist_ok=True)
        for n in ([name] if name else list(self.v.minds)):
            mind = self.mind(n)
            if mind is None:
                continue
            mind.bias.save(os.path.join(self.folder, "bias_" + n))
            if n in self.base and self.base[n].n:
                torch.save({"base": self.base[n].state(), "good": self.good.get(n), "pending": self.pending.get(n, 0.0)},
                           os.path.join(self.folder, f"experience_{n}.pt"))
        with open(os.path.join(self.folder, "readouts.json"), "w", encoding="utf-8") as f:
            json.dump(self.readouts, f, indent=1)
        with open(os.path.join(self.folder, "lessons.json"), "w", encoding="utf-8") as f:
            json.dump({"drift": self.drift, "marks": self.marks}, f, indent=1)

    def load(self):
        if not self.folder:
            return
        for n in self.v.minds:
            path, mind = os.path.join(self.folder, f"experience_{n}.pt"), self.mind(n)
            if mind is not None and os.path.exists(path):
                s = torch.load(path, map_location=mind.lm.dev, weights_only=False)
                self.base[n] = light.Baseline.from_state(s["base"], mind.lm.dev)
                if s.get("good") is not None:
                    self.good[n] = s["good"]
                self.pending[n] = s.get("pending", 0.0)
        path = os.path.join(self.folder, "readouts.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.readouts = json.load(f)
        path = os.path.join(self.folder, "lessons.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            self.drift, self.marks = d.get("drift") or {}, d.get("marks") or {}
