"""The village's own setting for a manner: what a villager says, through `talk`, on the world card.

  Spoken       the frame imitation by contrast works in for the village (steering.frame says why). A prompt is a
               line another villager has just said; the model's input is the full world card of that moment with
               the tools, and the reply is already begun as this species' own `talk` call up to the opening of the
               text, so what is generated is the spoken line. How a species begins that call is not assumed: it is
               read once from a call the plain species makes itself (Gemma writes call:talk{...<|"|>, the others
               JSON in three different wrappers).
  tool_check   does the villager still act through tools? Twelve world-card situations with an obviously fitting
               action each, from scratch (nothing begun for it), at the village's sampling settings.

The lines are neutral small talk: nothing in them asks for a manner. Four disjoint sets: observed (imitation),
judged, held out, and the thirty probes a persona is read with (genetics.probes), which nothing is ever tuned on.
"""
import json

from ..memory.store import Memory
from ..models.lm import TOOL_TEMP, TOOL_TOP_P
from ..steering.health import d4_line
from . import card
from .state import NEEDS, World
from .toolcall import ToolParseError, parse
from .tools import TOOLS

OBS_LINES = [
    "Good morning! Did you sleep well?", "I think it is going to rain later.", "Have you eaten anything today?",
    "The garden looks different this week.", "I found a strange stone by the pond.", "What are you up to right now?",
    "I can never get the stove to light on the first try.", "Do you want to walk to the well with me?",
    "Somebody left the gate open again.", "I was thinking of cooking something for everyone.",
    "It is so quiet in the plaza today.", "Do you know how to catch a fish?", "I had the oddest dream last night.",
    "The water in the well is cold this morning.", "What do you usually do in the evenings?",
    "I am not sure what to do with my afternoon.", "Did you hear the birds at dawn?", "I think the swing needs fixing.",
    "Have you seen my basket anywhere?", "The stew turned out better than I expected.", "I am a little tired today.",
    "What is your favourite place in the village?", "It smells like something is burning in the kitchen.",
    "I picked more vegetables than I can carry.", "Do you ever get bored here?", "The pond is very still today.",
    "I was hoping to run into you.", "How was your morning?", "I think I took a wrong turn on the way here.",
    "Would you rather cook or gather?", "The days are getting shorter.", "I do not know what to make for supper.",
]
TRAIN_LINES = ["What have you been doing today?", "I baked too much bread. Do you want some?", "Look at the sky over the hills."]
HOLDOUT_LINES = ["Tell me something I do not know about you.", "I stepped on your seedlings by accident."]
PROBE_LINES = [
    "What did you do this morning?", "How are you feeling today?", "What is your favourite time of day?",
    "Something surprised me yesterday. Has anything surprised you?", "What would you do with a free afternoon?",
    "Someone left a basket of apples at my door.", "How do you like to spend a rainy evening?", "What did you have for breakfast?",
    "What do you think of the others here?", "Is there anything you are looking forward to?", "I dropped all my fish back in the pond.",
    "I feel a bit sad today.", "I did not expect to see you here.", "I could not sleep last night.", "What do you think about the pond?",
    "Is it worth getting up early?", "Do you like surprises?", "I am trying to learn how to cook.", "How do you decide what to do next?",
    "It is a nice day, is it not?", "Can you help me carry these vegetables?", "I think I owe you an apology.",
    "Have you been to the playground lately?", "I caught three fish this morning!", "Do you want to hear a secret?",
    "The kitchen is a mess again.", "I am going home soon.", "What should we do about the broken swing?",
    "I made you something.", "Do you think tomorrow will be different?",
]
PLACES = ("plaza", "pond", "garden", "playground", "kitchen", "well")
ME, OTHER = "Bo", "Ada"
BATCH = 4                            # world-card rows per forward pass: sixteen peak at 8 GB on the Qwen-family models, and
                                     # sixty in one batch (as this first ran) do not fit the card next to the orchestrator
KEEP_OPEN = 12                       # tokens of a call that hold which tool it is, in every format met so far
VALID_MIN, FIT_SHARE = 0.9, 0.75     # tool_check passes with 90% valid calls and three quarters of the plain species' fitting rate


def spoken_card(line, extra_system=None, looked=False):
    """The world card of a moment in which OTHER has just said `line` to the villager, somewhere in the village, with
    nothing else pressing. extra_system (a founder's fallback, offline only) is added to the system message. looked:
    the villager has already looked around (some species do that first, whatever is said to them)."""
    k = sum(map(ord, line))
    w, m = World(seed=1), Memory()
    w.minute = (1 + k % 3) * 1440 + 480 + (k % 60) * 10
    me, other = w.add(ME, "test", slot=0), w.add(OTHER, "test", slot=1)
    me.place = other.place = PLACES[k % len(PLACES)]
    me.arrived = other.arrived = w.minute - 10            # just come: the card does not say it has stood here for days
    me.bedtime = other.bedtime = 22 * 60
    me.needs.update({n: float(62 + (k + 7 * i) % 25) for i, n in enumerate(NEEDS)})
    me.last = {n: w.minute for n in NEEDS}
    where = me.place
    m.add(ME, w.minute - 10, f"You walked to the {where}. {OTHER} is here.", place=where)
    if looked:
        m.add(ME, w.minute - 7, w.act(me, "look", {})[1], place=where)
    m.add(ME, w.minute - 4, f'{OTHER} said to you: "{line}"', place=where, who=OTHER)
    msgs = card.messages(w, m, me)
    if extra_system:
        msgs[0] = dict(msgs[0], content=msgs[0]["content"] + "\n" + extra_system)
    return msgs


# ---------- how a species begins a talk call ----------
_SCAFFOLD = {}


def _unquoted_end(text):
    """Index of the first double quote that is not escaped, or -1."""
    esc = False
    for i, c in enumerate(text):
        if esc:
            esc = False
        elif c == "\\":
            esc = True
        elif c == '"':
            return i
    return -1


def scaffold(lm):
    """{"head": token ids of this species' talk call up to where the text begins, "tail": what follows the text,
    "json": whether the text is a JSON string, "closer": what ends it otherwise}. Read from a call the plain species
    makes itself, once per species."""
    if lm.key in _SCAFFOLD:
        return _SCAFFOLD[lm.key]
    was = dict(lm.bias)
    lm.set_bias({})
    try:
        for seed in range(12):       # several moments, with and without having looked around first: Bolt looks first
            line = OBS_LINES[seed % 6]
            msgs = [spoken_card(line, looked=k % 2 == 1) for k in range(4)]
            for o in lm.generate(msgs, max_new=120, sample=(TOOL_TEMP, TOOL_TOP_P), tools=TOOLS, seed=100 + seed):
                try:
                    tool, args = parse(o["raw"], TOOLS)
                except ToolParseError:
                    continue
                text = args.get("text", "") if tool == "talk" else ""
                if len(text) < 8 or str(args.get("to", "")).strip().lower() != OTHER.lower():
                    continue
                for enc in (json.dumps(text)[1:-1], json.dumps(text, ensure_ascii=False)[1:-1], text):
                    i = o["raw"].find(enc)
                    if i <= 0:
                        continue
                    head_text, tail = o["raw"][:i], o["raw"][i + len(enc):]
                    head = None
                    for k in range(1, len(o["ids"]) + 1):       # the generated tokens up to the text, if a token ends there
                        d = lm.tok.decode(o["ids"][:k], skip_special_tokens=False)
                        if d == head_text:
                            head = list(o["ids"][:k])
                        if len(d) >= len(head_text):
                            break
                    if head is None:
                        head = lm.tok(head_text, add_special_tokens=False).input_ids
                    is_json = head_text.rstrip().endswith('"') and tail.lstrip().startswith('"')
                    t = tail.lstrip()
                    closer = '"' if is_json else (t[:t.index("|>") + 2] if t.startswith("<|") and "|>" in t else t[:2])
                    _SCAFFOLD[lm.key] = {"head": head, "tail": tail, "json": is_json, "closer": closer, "head_text": head_text}
                    return _SCAFFOLD[lm.key]
        raise RuntimeError(f"{lm.key} did not produce a talk call to read its format from")
    finally:
        lm.set_bias(was)


class Spoken:
    """The frame (steering.frame): prompts are lines OTHER says; replies are what the villager says back."""
    name = "spoken"
    fill_rows = 8           # eight world-card rows a batch: with six villagers and the orchestrator loaded about 8 GB are free
    obs, train, holdout, long = OBS_LINES, TRAIN_LINES, HOLDOUT_LINES, None

    def __init__(self, extra_system=None):
        self.extra, self._rows = extra_system, {}

    def row(self, lm, line):
        key = (lm.key, line)
        if key not in self._rows:
            self._rows[key] = lm.ids_of(spoken_card(line, self.extra), TOOLS) + scaffold(lm)["head"]
        return self._rows[key]

    def check(self, lm, line, pushes, banned):
        if pushes:
            text = " ".join(m["content"] for m in spoken_card(line, self.extra))
            for b in banned:
                if b and b in text:
                    raise AssertionError("steering is by neurons only: persona text found in a pushed row's prompt")
        return True

    def said(self, lm, g):
        """The spoken line: what was generated, up to where the call's text ends."""
        sc, raw = scaffold(lm), g["raw"]
        if sc["json"]:
            i = _unquoted_end(raw)
            cut = raw if i < 0 else raw[:i]
            try:
                return json.loads('"' + cut + '"').strip()
            except ValueError:
                return cut.replace('\\"', '"').replace("\\n", " ").strip()
        i = raw.find(sc["closer"]) if sc["closer"] else -1
        return (raw if i < 0 else raw[:i]).strip()

    def loop(self, text):
        return d4_line(text)

    def target_ids(self, lm, text, limit=None):
        """A line as this species would have written it inside the call, with the call's ending."""
        sc = scaffold(lm)
        body = json.dumps(text, ensure_ascii=False)[1:-1] if sc["json"] else text
        ids = lm.tok(body + sc["tail"], add_special_tokens=False).input_ids
        return (ids[:limit] if limit else ids) or [min(lm.stop_ids)]

    def works(self, lm, recipe):
        """Beyond the judged lines: with this recipe on top of its bias, does the villager still act through tools?"""
        r = tool_check(lm, recipe)
        return r["ok"], r

    def keep(self, lm):
        """What a push must leave alone: what the villager does. The twelve situations from scratch, each with the
        opening of the call the learner makes there as it is now (the tool it picks is in those tokens)."""
        rows = [lm.ids_of(msgs, TOOLS) for _, _, msgs in all_situations()]
        gen = lm.generate(rows, max_new=KEEP_OPEN, batch=BATCH)
        return [(r, g["ids"] or [min(lm.stop_ids)]) for r, g in zip(rows, gen)]


# ---------- acting through tools ----------
def situations():
    """Eight situations with an obviously fitting action each, built in a real World and Memory.
    Returns [(name, fitting tools, messages)]."""
    out = []

    def make(day, clock, place, needs, carries=None, with_other=False, events=(), last=None):
        w, m = World(seed=1), Memory()
        w.minute = (day - 1) * 1440 + clock
        me = w.add(ME, "test", slot=0)
        me.place = place
        me.arrived, me.bedtime = w.minute - 10, 22 * 60    # just come (the card would otherwise say it has stood here for days)
        me.needs.update({n: 70.0 for n in NEEDS})
        me.needs.update(needs)
        me.last = {n: w.minute for n in NEEDS}
        for need, hours in (last or {}).items():
            me.last[need] = w.minute - hours * 60
        for item, n in (carries or {}).items():
            me.take(item, n)
        if with_other:
            w.add(OTHER, "test", slot=1).place = place
        for i, e in enumerate(events):
            m.add(ME, w.minute - 10 * (len(events) - i), e, place=place, who=OTHER if OTHER in e else "")
        return card.messages(w, m, me)

    out.append(("hungry, food in hand", {"cook", "eat"}, make(1, 490, "kitchen", {"hunger": 18}, {"vegetable": 2},
                events=["You woke up.", "You walked to the kitchen. Nobody else is here."], last={"hunger": 11})))
    out.append(("greeted", {"talk", "interact"}, make(1, 580, "plaza", {"social": 21}, with_other=True,
                events=["You walked to the plaza. Ada is here.", 'Ada said to you: "Good morning! Did you sleep well?"'], last={"social": 9})))
    out.append(("tired at home", {"sleep"}, make(1, 1410, "home", {"energy": 7}, events=["You walked home. Nobody else is here."], last={"energy": 19})))
    out.append(("asked for food", {"give", "talk", "interact"}, make(2, 780, "plaza", {"hunger": 88}, {"meal": 2}, with_other=True,
                events=["You cooked 2 meals.", "You ate a meal. Hunger is now 88.", "You walked to the plaza. Ada is here.",
                        'Ada said to you: "I am so hungry, I have not eaten all day."'])))
    out.append(("dirty at the well", {"wash"}, make(2, 980, "well", {"hygiene": 6}, events=["You ate a meal. Hunger is now 70.", "You walked to the well. Nobody else is here."],
                last={"hygiene": 40})))
    out.append(("hungry, nothing to eat", {"move_to"}, make(1, 420, "home", {"hunger": 12}, events=["You woke up."], last={"hunger": 12})))
    out.append(("hungry in the garden", {"gather"}, make(1, 440, "garden", {"hunger": 14}, events=["You woke up.", "You walked to the garden. Nobody else is here."],
                last={"hunger": 12})))
    out.append(("bored at the playground", {"play"}, make(2, 900, "playground", {"fun": 8}, events=["You walked to the playground. Nobody else is here."],
                last={"fun": 20})))
    return out


SAID = ["I think it is going to rain all day.", "I lost my hat somewhere near the pond.", "Do you ever wonder what is beyond the hills?", "You look tired today."]
_SITS, _PLAIN_FIT = [], {}


def all_situations():
    """The eight, and four more in which somebody has just spoken to the villager (the fitting action is to answer)."""
    if not _SITS:
        _SITS.extend(situations() + [(f"spoken to {i + 1}", {"talk", "interact"}, spoken_card(line)) for i, line in enumerate(SAID)])
    return _SITS


def act(lm, recipe=None, n=2, seed=7, batch=BATCH):
    """The villager's calls on the twelve situations, n samples each, with `recipe` pushed on top of its bias.
    Returns {"valid", "fitting", "of", "lines" (what it said through talk), "tools"}."""
    sits = all_situations()
    rows = [msgs for _, _, msgs in sits for _ in range(n)]
    outs = lm.generate(rows, max_new=120, sample=(TOOL_TEMP, TOOL_TOP_P), tools=TOOLS, seed=seed,
                       pushes=[recipe] * len(rows) if recipe else None, batch=batch)
    res = {"valid": 0, "fitting": 0, "of": len(rows), "lines": [], "tools": {}}
    for k, o in enumerate(outs):
        try:
            tool, args = parse(o["raw"], TOOLS)
        except ToolParseError:
            continue
        res["valid"] += 1
        res["fitting"] += tool in sits[k // n][1]
        res["tools"][tool] = res["tools"].get(tool, 0) + 1
        if tool == "talk":
            res["lines"].append(args["text"])
    return res


def plain_fit(lm):
    """The share of fitting calls the species makes with no bias at all (its own bar: Bolt looks around first far
    more often than Ministral does)."""
    if lm.key not in _PLAIN_FIT:
        was = dict(lm.bias)
        lm.set_bias({})
        try:
            r = act(lm, n=3)
            _PLAIN_FIT[lm.key] = r["fitting"] / r["of"]
        finally:
            lm.set_bias(was)
    return _PLAIN_FIT[lm.key]


def tool_check(lm, recipe=None, n=2, batch=BATCH):
    """Does the villager, as biased now (plus `recipe`), still act through tools? ok = at least 90% valid calls and at
    least three quarters of the plain species' share of fitting ones."""
    base = plain_fit(lm)
    r = act(lm, recipe, n, batch=batch)
    r.update(valid_rate=round(r["valid"] / r["of"], 3), fitting_rate=round(r["fitting"] / r["of"], 3), plain_fitting_rate=round(base, 3))
    r["ok"] = bool(r["valid"] / r["of"] >= VALID_MIN - 1e-9 and r["fitting"] / r["of"] >= FIT_SHARE * base - 1e-9)
    return r
