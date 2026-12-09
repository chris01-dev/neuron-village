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
from .spoken import tool_check
from .tools import TOOLS

STEP = 0.04           # push (summed over sites) of a step after an experience of valence 1 and intensity 1
CHECK_AT = 0.12       # accumulated push since the last language check that triggers the next one
AFFINITY_MAX = 0.3    # the most one interaction can move affinity

VERDICT = ("In a village simulation, {a} and {b} just had this interaction at {place}:\n{transcript}\n\n"
           "Say how it went for each of them:\n"
           "- valence: from -1 (it went badly for them) to 1 (it went well for them)\n"
           "- intensity: from 0 (trivial) to 1 (it mattered a great deal to them)\n"
           "- affinity_change: how much their feeling toward the other changed, from -0.3 (much worse) to 0.3 (much better)\n"
           '- memory: one short factual sentence addressed to them as "you": what happened and how it went. '
           "Do not describe what anyone is like.\n"
           'Answer as JSON: "first" is {a}, "second" is {b}.')
_ONE = {"type": "object", "properties": {"valence": {"type": "number"}, "intensity": {"type": "number"},
                                         "affinity_change": {"type": "number"}, "memory": {"type": "string"}},
        "required": ["valence", "intensity", "affinity_change", "memory"], "additionalProperties": False}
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
    def __init__(self, village, orch, judge, folder=None, step=STEP, check_at=CHECK_AT, neurons=True, readout_every=1):
        self.v, self.orch, self.judge, self.folder = village, orch, judge, folder
        self.step, self.check_at, self.neurons = step, check_at, neurons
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
            self.interaction(e)
        elif e["kind"] == "sleep":
            self.sleep(e["name"])

    def mind(self, name):
        m = self.v.minds.get(name)
        return m if m is not None and hasattr(m, "lm") else None

    # ---------- 1. the verdict ----------
    def verdict(self, e):
        a, b = e["participants"]
        if e["type"] == "gift":
            text = f"{a} {e['transcript'][0][1]}."
        else:
            text = "\n".join(f'{who} said to {b if who == a else a}: "{line}"' for who, line in e["transcript"])
            if e["type"] == "ignored":
                text += f"\n{b} did not answer."
            elif e["type"] == "refused":
                text += f"\n{b} did not agree."
        place = "home" if e.get("place") in (None, "home") else "the " + e["place"]
        self.asked = VERDICT.format(a=a, b=b, place=place, transcript=text)     # kept for the debug view
        out = self.orch.chat(self.asked, schema=VERDICT_SCHEMA, max_tokens=200)["json"]
        res = {}
        for name, other, key in ((a, b, "first"), (b, a, "second")):
            o = out.get(key) or {}
            memory = " ".join(str(o.get("memory", "")).split())[:240]
            valence = clamp(o.get("valence"), -1.0, 1.0)
            if not memory or TRAIT.search(memory):
                self.stats["trait_memories"] += bool(memory)
                went = "it went well" if valence > 0.25 else "it went badly" if valence < -0.25 else "it went all right"
                what = {"gift": f"{a} gave {b} something" if name != a else f"You gave {b} something",
                        "ignored": f"You spoke to {b} and got no answer" if name == a else f"{a} spoke to you and you did not answer"}
                memory = what.get(e["type"], f"You talked with {other}") + f" at {place}; {went}."
            res[name] = {"valence": valence, "intensity": clamp(o.get("intensity"), 0.0, 1.0),
                         "affinity_change": clamp(o.get("affinity_change"), -AFFINITY_MAX, AFFINITY_MAX), "memory": memory}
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
            report["changes"][name] = {"affinity": round(affinity, 3)}
            if self.neurons and self.mind(name) is not None:
                report["changes"][name].update(self.change(name, other, e, vd, affinity))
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
        mine = [(i, c) for i, (who, c) in enumerate(e.get("_captures") or []) if who == name and c and c.get("ids")]
        if not mine:
            return {"neurons": 0, "why": "took no turn in it"}
        said = {i: line for i, (who, line) in enumerate(e["transcript"])}
        theirs = [line for who, line in e["transcript"] if who == other] if e["type"] in ("conversation", "refused") else []
        base = self.base.setdefault(name, light.Baseline())
        self.good.setdefault(name, dict(bias.doses))
        heads = [lm.ids_of(c["messages"], c.get("tools") or TOOLS) for _, c in mine]
        rows = [(h, c["ids"]) for h, (_, c) in zip(heads, mine)]
        pairs = []
        for j, (h, (i, c)) in enumerate(zip(heads, mine)):   # the other's lines as this villager's own turns
            if theirs:
                line = theirs[j % len(theirs)]
                swapped = as_own_call(c["raw"], said.get(i, ""), line)
                pairs.append((h, lm.reply_ids(swapped if swapped is not None else line, limit=160)))
        mind.wear()
        f = lm.forced(rows + pairs, capture=True, want_lp=False, batch=8)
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
                delta, n = light.influence(lm, base, acts, resid, torch.stack(f["acts"][T:]), torch.stack(f["resid"][T:]), size, sign)
                if delta:
                    bias.add(delta, {"kind": "influence", **cause, "affinity": round(affinity, 2), "push": round(size, 4)})
                    out.update(influence=len(delta), neurons=out["neurons"] + len(delta))
                    added += size
                else:
                    self.stats["no_candidates"] += 1
        elif not base.ready():
            out["why"] = f"baseline has {base.n} of {light.WARMUP} turns"
        base.update(acts, resid)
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
        ok, rows = language_check(mind.lm, self.judge)
        acts = tool_check(mind.lm, n=1)           # a villager that talks well but no longer calls tools is broken too
        ok = bool(ok and acts["ok"])
        self.stats["checks"] += 1
        self.language[name] = {"ok": ok, "coherent": round(sum(r["coherent"] for r in rows) / len(rows), 2)}
        if ok:
            self.good[name] = dict(mind.bias.doses)
        else:
            self.stats["rollbacks"] += 1
            mind.bias.replace(self.good.get(name, {}), {"kind": "rollback", "why": "language check failed (" + why + ")",
                                                        "replies": [r["text"][:120] for r in rows],
                                                        "coherent": [round(r["coherent"], 1) for r in rows], "d4": [r["d4"] for r in rows]})
            mind.wear()
            self.language[name]["ok"] = True     # it is back on a bias that passed
            self.v.emit("rollback", name=name, why=why, replies=[r["text"][:160] for r in rows])
        self.pending[name] = 0.0
        return ok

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
            out.update(doses_pruned=len(dropped), language_ok=self.check(name, why="sleep"),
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
