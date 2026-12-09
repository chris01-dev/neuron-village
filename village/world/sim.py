"""The turn scheduler: villagers act one at a time in rotation, each turn one tool call; a conversation is a bounded
exchange between two villagers at the same place.

A villager's mind is anything with `reply(messages, seed) -> raw text` (see village.world.agents: a language model
with its personality bias, or a scripted stand-in for tests). The scheduler builds the world card, asks for a reply,
parses the tool call (retrying twice on a malformed one, then falling back to `wait`), carries it out, and writes what
happened into the memories of everyone involved.

Hooks: `listeners` are called with every event (the experience system of phase 5, the genetics of phase 6 and the
front end of phase 7 all listen here); the scheduler itself knows nothing about neurons.

Loop prevention (section 8): the world blocks the same tool and arguments three times in a row; a conversation is
capped; the same two villagers cannot start another one before a cooldown has passed (and whoever got no answer cannot
ask the same villager again at once, while the one spoken to may still answer later); a line that fails the loop
check is treated as malformed; the same line is not written to a villager's memory twice in a row.
"""
import json
import os
import random
import time
from difflib import SequenceMatcher

from ..steering.health import D4_MIN, d4
from . import card
from . import economy as eco
from .state import GESTURES, NEEDS, World
from .toolcall import ToolParseError, parse
from .tools import TOOLS

SAME_LINE, SAID_KEPT = 0.8, 5   # a line this similar to one of the speaker's last five is asked for again: a villager was
                                # seen answering three different questions with the same apology, word for word
MAX_LINES = 12           # lines in one conversation, both speakers together (the most: see DEPTH)
# How much two villagers say to each other grows with what they are to each other: level -> (words in one line, lines in
# one conversation). 0 on bad terms, 1 barely met, 2 know each other well, 3 friends, 4 close friends.
DEPTH = {0: (18, 4), 1: (40, 6), 2: (80, 8), 3: (130, 10), 4: (220, MAX_LINES)}
STROLL = ("look", "wait", "eat", "work", "gather", "play")     # after these a villager has moved about its place


def trim(text, words):
    """A line cut to whole sentences within a number of words (the first sentence is cut short if it alone is longer)."""
    if len(text.split()) <= words:
        return text
    out = []
    for part in __import__("re").findall(r"[^.!?]+[.!?]+[\"')\]]*|[^.!?]+$", text):
        if len(" ".join(out + [part]).split()) > words:
            break
        out.append(part.strip())
    if out:
        return " ".join(out)
    return " ".join(text.split()[:words]).rstrip(",;:") + "."
COOLDOWN = 45            # minutes before the same two villagers can start another conversation: time to talk to someone else
DATE_AFFINITY = 0.15     # how much closer a date brings two villagers, on top of how it went
LINE_MINUTES = 2         # game time one line of conversation takes
RETRIES = 1              # malformed tool call: asked once more, then it waits (a second retry made a failed turn take ten seconds)
ALONE_TOKENS = 170       # room for any call that is not a line to someone (a work of art with its words is the longest)
SOCIAL_PER_LINE = 7.0
# A turn told in the third person, for a transcript: what someone did in answer to something done toward them.
DID = {"move_to": "walks away to the {place}", "look": "looks around", "wait": "does nothing", "eat": "eats", "gather": "gathers",
       "cook": "cooks", "sleep": "goes to sleep", "wash": "washes", "play": "plays", "use": "uses the {object}", "give": "gives {to} a {item}",
       "knock": "goes to knock on {on}'s door", "open_door": "opens the door", "make_art": "starts on a {form}",
       "invite": "asks {to} to come to the {place}", "accept": "accepts", "propose_family": "proposes a family to {to}", "work": "goes back to work",
       "sell": "sells some {item}", "buy": "buys a {item}", "trade": "offers {to} {give} for {want}"}


def did(rec):
    """One turn as a line of a transcript: [who, text] when it was something said, [who, text, "act"] otherwise."""
    name, tool, a = rec["name"], rec["tool"], rec["args"]
    if tool == "talk" and rec["ok"]:
        return [name, a["text"]]
    if tool == "interact" and rec["ok"]:
        return [name, GESTURES[a["action"]][2].format(o=a["to"]), "act"]
    if not rec["ok"]:
        return [name, "does nothing", "act"]
    try:
        return [name, DID.get(tool, tool.replace("_", " ")).format(**a), "act"]
    except KeyError:
        return [name, tool.replace("_", " "), "act"]


class Village:
    def __init__(self, world, memory, minds, seed=0, log_path=None):
        self.world, self.memory, self.minds = world, memory, minds     # minds: {villager name: mind}
        self.rng = random.Random(seed)
        self.listeners = []
        self.between = []            # called after every step: long work that is spread between turns (gestation)
        self.order, self.cursor = [], 0
        self.last_talk = {}          # frozenset({a, b}) -> minute their last conversation ended
        self.said = {}               # villager -> the last lines it said (a line it has just said is not accepted again)
        self.unanswered = {}         # (a, b) -> minute a spoke to b and got no answer
        self._last_line = {}         # villager -> the last line written to its memory
        self.turns = 0
        self.log_path = log_path
        self.paused = False
        self._capture = None
        world.talked, world.talk_cooldown = self.last_talk, COOLDOWN       # the card says who has just been talked with
        world.feel = lambda a, b: (self.memory.relationship(a, b) or {}).get("affinity")
        self._want_day = {}          # villager -> the day its wants were last looked at
        self._knocks = {}            # who knocked -> that turn, for when the door opens
        self.acting = ""             # whose turn is being taken
        self.status = ""             # what the village is busy with besides turns (shown in the top bar)
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    # ---------- events ----------
    def emit(self, kind, **data):
        event = {"kind": kind, "minute": self.world.minute, "day": self.world.day, **data}
        for fn in list(self.listeners):
            fn(event)
        if self.log_path:   # fields starting with "_" are for listeners only (token ids, tensors): not logged
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({k: x for k, x in event.items() if not k.startswith("_")}, ensure_ascii=False, default=str) + "\n")
        return event

    def remember(self, name, text, who="", valence=0.0, importance=0.3):
        """One line into a villager's memory. The same line twice in a row is kept once: in the first headless run a
        villager's whole card was the repeat block's message, eight times over, and it never left it."""
        if self._last_line.get(name) == text:
            return
        self._last_line[name] = text
        v = self.world.villagers[name]
        self.memory.add(name, self.world.minute, text, place=v.place, who=who, valence=valence, importance=importance)

    # ---------- what they are to each other ----------
    def level(self, a, b):
        """How far a and b have come with each other, 0 to 4, by the one who feels less for the other."""
        def one(x, y):
            r = self.memory.relationship(x, y)
            if r is None:
                return 1
            k = card.bond(r)
            return {"a close friend": 4, "a friend": 3, "someone you know well": 2, "someone you have met": 1}.get(k, 0)
        return min(one(a, b), one(b, a))

    def wants(self, v):
        """Once a day a villager comes to want something: a thing from the market it does not have, or, when it has
        a friend, to give that friend a gift."""
        if self._want_day.get(v.name) == self.world.day:
            return
        self._want_day[v.name] = self.world.day
        if len(v.wants) >= eco.MAX_WANTS:
            return
        friends = [o for o, r in self.memory.relationships(v.name).items() if r["affinity"] >= 0.25 and o in self.world.villagers
                   and not self.world.villagers[o].retired and f"gift for {o}" not in v.wants]
        if friends and self.rng.random() < 0.5:
            v.wants.append("gift for " + self.rng.choice(friends))
            return
        free = [g for g, (_, kind, _) in eco.GOODS.items() if kind not in ("once", "food", "gift") and not v.has(g) and g not in v.furniture and g not in v.wants]
        if free:
            v.wants.append(self.rng.choice(free))

    # ---------- one turn ----------
    def ask(self, name, note=""):
        """One reply from a villager: the card, the raw output, the parsed call. A malformed call is asked again with
        the parser's one-line reason, RETRIES times; then the villager waits."""
        v, mind = self.world.villagers[name], self.minds[name]
        tries, t0 = [], time.time()
        self.acting = name
        extra = note
        tools = self.world.offered(v, TOOLS)
        # how long the reply may run: a line can be no longer than the closest of those present allows (it would be cut
        # anyway), so the model is not left writing two hundred words to someone it has just met
        near = [o.name for o in self.world.here(v, awake_only=True)]
        room = max(ALONE_TOKENS, int(DEPTH[max(self.level(name, o) for o in near)][0] * 2) + 70) if near else ALONE_TOKENS
        for attempt in range(RETRIES + 1):
            msgs = card.messages(self.world, self.memory, v, extra)
            raw = mind.reply(msgs, seed=self.rng.randrange(2 ** 31), tools=tools, max_new=room)
            try:
                call = parse(raw, tools)
                if call[0] == "talk" and len(call[1]["text"].split()) > 7 and d4(call[1]["text"]) < D4_MIN:
                    raise ToolParseError("What you said repeated itself. Say it once.")
                if call[0] == "talk" and any(SequenceMatcher(None, call[1]["text"].lower(), old.lower()).ratio() >= SAME_LINE
                                             for old in self.said.get(name, ())):
                    raise ToolParseError("You have already said that. Say something new, or do something else.")
                if call[0] == "talk" and call[1]["text"].rstrip().endswith("?") and len(self.said.get(name, ())) >= 2 \
                        and all(old.rstrip().endswith("?") for old in self.said[name][-2:]):
                    raise ToolParseError("Your last lines were all questions. Tell something this time: how you are, what you did, what you mean to do.")
                if call[0] == "talk" and self.world.by_name(call[1]["to"]) is not None:
                    call[1]["text"] = trim(call[1]["text"], DEPTH[self.level(name, self.world.by_name(call[1]["to"]).name)][0])
                last = getattr(mind, "last", None)
                tries.append({"messages": msgs, "raw": raw})
                self._capture = {"messages": msgs, "raw": raw, "ids": last["ids"] if last else None, "tools": tools}
                return call, tries, time.time() - t0
            except ToolParseError as e:
                tries.append({"messages": msgs, "raw": raw, "error": str(e)})
                extra = (note + "\n" if note else "") + f"Your last reply was not a valid tool call. {e}"
        self._capture = None
        return ("wait" if any(t["function"]["name"] == "wait" for t in tools) else "look", {}), tries, time.time() - t0

    def turn(self, name, note="", in_conversation=None):
        """A villager's whole turn. Returns the event record."""
        w, v = self.world, self.world.villagers[name]
        if v.place == "doorstep":            # nobody waits at the door of a home whose owner has gone out or to sleep
            o = w.by_name(v.knocking)
            if o is None or o.asleep or o.place != "home" or w.host(o) != o.slot:
                self.remember(name, f"{v.knocking} {'went to sleep' if o is not None and o.asleep else 'is not at home any more'}. You walked back to the plaza.", who=v.knocking)
                v.place, v.knocking, v.arrived = "plaza", "", w.minute
                w.place_on_tile(v)
        self.wants(v)
        call, tries, secs = self.ask(name, note)
        tool, args = call
        capture = self._capture     # this turn as the model saw and wrote it, for the experience system
        ok, result = w.act(v, tool, args)
        toward = w.by_name(args.get("to")) if ok and args.get("to") else None
        if toward is not None:
            w.approach(v, toward)        # whoever speaks to someone or does something toward them walks up to them
        elif ok and tool in STROLL and not v.asleep and v.place in card.PLACES:
            w.place_on_tile(v)           # and nobody stands rooted to one tile all day
        self.turns += 1
        rec = {"name": name, "tool": tool, "args": args, "ok": ok, "result": result, "tries": tries, "seconds": round(secs, 2),
               "place": v.place, "fallback": len(tries) > RETRIES and "error" in tries[-1], "_capture": capture}
        if tool == "talk" and ok:
            other = result
            pair = frozenset((name, other))
            if in_conversation is None and w.minute - self.last_talk.get(pair, -10 ** 9) < COOLDOWN:
                rec.update(ok=False, result=f"You talked with {other} a short while ago. Give it some time.")
                self.remember(name, rec["result"])
                return self.emit("turn", **rec)
            if in_conversation is None and w.minute - self.unanswered.get((name, other), -10 ** 9) < COOLDOWN:
                rec.update(ok=False, result=f"You spoke to {other} a short while ago and got no answer. Give it some time.")
                self.remember(name, rec["result"])
                return self.emit("turn", **rec)
            rec["result"] = f'You said to {other}: "{args["text"]}"'
            self.say(name, other, args["text"])
            self.emit("turn", **rec)
            if in_conversation is None:
                self.converse(name, other, args["text"], capture)
            return rec
        self.remember(name, result, who=args.get("to", ""))
        self.emit("turn", **rec)
        if tool == "move_to" and ok and in_conversation is None and not note.startswith("You have just arrived"):
            met = [o.name for o in w.here(v, awake_only=True)]
            if met:                          # walking in on someone is a moment of its own: the arriver acts again at once
                self.turn(name, note=f"You have just arrived. {', '.join(met)} {'is' if len(met) == 1 else 'are'} here.")
        if tool == "give" and ok:
            o = w.find(v, args["to"]) or next(x for x in w.villagers.values() if x.name.lower() == args["to"].lower())
            self.remember(o.name, f"{name} gave you a {result.split(' a ')[-1].rstrip('.')}.", who=name, valence=0.3, importance=0.5)
            self.emit("interaction", type="gift", participants=[name, o.name], place=v.place,
                      transcript=[[name, f"gives {o.name} a {result.split(' a ')[-1].rstrip('.')}", "act"]], _captures=[(name, capture)])
        if tool == "propose_family" and ok:
            o = w.find(v, args["to"])
            self.remember(o.name, f"{name} proposed starting a family with you.", who=name, importance=0.7)
            self.emit("proposal", **{"from": name, "to": o.name, "mutual": (o.name, name) in w.proposals})
        if tool == "sleep" and ok:
            self.emit("sleep", name=name)
        if tool == "make_art" and ok:
            self.emit("art", **w.artworks[-1])
        if ok and tool == "buy" and "You had wanted one." in result:      # something gone right on its own account
            self.emit("reward", name=name, what=f"buys the {args['item']} it had wanted", valence=0.7, intensity=0.6, lesson="more money-minded",
                      why=f"{name} earned the coins for the {args['item']} and got what it wanted.", _capture=capture)
        if ok and tool == "use" and "in your home. In your home now" in result:
            self.emit("reward", name=name, what=f"puts a {args['object']} in its home", valence=0.5, intensity=0.4, lesson="none", why="", _capture=capture)
        if tool == "open_door" and ok:
            for g in w.let_in:
                self.remember(g, f"{name} opened the door and let you in.", who=name, valence=0.3, importance=0.5)
                self.emit("interaction", type="visit", participants=[g, name], place="home",
                          transcript=[[g, f"knocks on {name}'s door", "act"], [name, f"opens the door and lets {g} in", "act"]],
                          _captures=[(g, self._knocks.pop(g, None)), (name, capture)])
        if tool in ("interact", "invite", "knock", "trade") and ok:
            self.toward(rec, in_conversation)
        return rec

    def toward(self, rec, in_conversation):
        """What follows when a villager does something toward another (a gesture, an invitation, a knock): the other
        is told, and answers at once with a turn of its own: anything it likes. The two turns together are one
        interaction, which the experience system reads like a conversation. A turn that was itself an answer is not
        answered again."""
        w, name, tool, a = self.world, rec["name"], rec["tool"], rec["args"]
        o = w.by_name(a.get("to") or a.get("on"))
        if o is None:
            return
        if tool == "interact":
            first, kind = [name, GESTURES[a["action"]][2].format(o=o.name), "act"], "gesture"
            told, note = GESTURES[a["action"]][1].format(v=name), GESTURES[a["action"]][1].format(v=name)
        elif tool == "trade":
            offer = w.offers.get(o.name, {}).get("text", "a trade")
            first, kind = [name, f"offers {o.name} {offer}", "act"], "trade"
            told = f"{name} offered you {offer}."
            note = told + " Call accept to take it."
        elif tool == "invite":
            date = w.invites.get(o.name, {}).get("kind") == "date"
            first, kind = [name, f"asks {o.name} {'out on a date, to' if date else 'to come to'} the {a['place']}{'' if date else ' together'}", "act"], "date" if date else "invitation"
            told = f"{name} asked you {'out on a date, to' if date else 'to come to'} the {a['place']}{'' if date else ' together'}."
            note = told + " Call accept to go."
        else:
            first, kind = [name, f"knocks on {o.name}'s door", "act"], "knock"
            told = note = f"{name} is knocking at your door."
            self._knocks[name] = rec["_capture"]
        self.remember(o.name, told, who=name, importance=0.5)
        place = rec["place"]
        if in_conversation is not None:      # itself an answer: it is already part of the interaction it answers
            w.offers.pop(o.name, None)
            w.invites.pop(o.name, None)
            return
        if o.asleep or o.name not in self.minds:
            w.offers.pop(o.name, None)
            w.invites.pop(o.name, None)
            self.emit("interaction", type=kind, participants=[name, o.name], place=place, transcript=[first], _captures=[(name, rec["_capture"])])
            return
        back = self.turn(o.name, note=note, in_conversation=name)
        w.offers.pop(o.name, None)           # an offer stands for the one turn in which it can be answered
        asked = w.invites.pop(o.name, None)
        if back["tool"] == "talk" and back["ok"] and back["args"]["to"].strip().lower() == name.lower():
            self.converse(o.name, name, back["args"]["text"], back["_capture"], before=[first], before_captures=[(name, rec["_capture"])])
            return
        answer = did(back)
        went = tool == "invite" and back["ok"] and (back["tool"] == "accept" or (back["tool"] == "move_to" and back["args"]["place"] == a["place"]))
        if went:
            date = kind == "date"
            what = w.last_outing["did"] if back["tool"] == "accept" else w.outing(w.villagers[name], o, a["place"], kind if date else "outing")
            answer = [o.name, f"comes along, and they {what} together", "act"]
            self.remember(name, f"{o.name} came with you to the {a['place']}{' on a date' if date else ''}, and you {what} together.", who=o.name, valence=0.5, importance=0.6)
            if back["tool"] != "accept":
                self.remember(o.name, f"You and {name} {what} together at the {a['place']}.", who=name, valence=0.5, importance=0.6)
            if date:                             # a date brings two villagers closer, whatever else comes of it
                for x, y in ((name, o.name), (o.name, name)):
                    self.memory.meet(x, y, w.minute, 0.6, DATE_AFFINITY)
                from .state import COUPLE_AFTER
                n = w.dates.get("|".join(sorted((name, o.name))), 0)
                if n == COUPLE_AFTER:            # a couple: each has, in effect, proposed a family to the other
                    w.proposals[(name, o.name)] = w.proposals[(o.name, name)] = w.minute
                    for x, y in ((name, o.name), (o.name, name)):
                        self.remember(x, f"You and {y} are a couple now.", who=y, valence=0.8, importance=0.9)
                    self.emit("couple", a=name, b=o.name, dates=n)
        elif tool == "invite":
            answer = [o.name, "does not come" if back["tool"] in ("wait", "look") or not back["ok"] else answer[1], "act"]
            self.remember(name, f"{o.name} did not come along.", who=o.name, valence=-0.2, importance=0.4)
        elif tool == "trade" and back["tool"] == "accept" and back["ok"]:
            answer = [o.name, "accepts", "act"]
            self.remember(name, f"{o.name} accepted your trade: {first[1].split(' ', 2)[2]}.", who=o.name, valence=0.3, importance=0.5)
        elif tool == "trade":
            answer = [o.name, "does not take the offer", "act"]
            self.remember(name, f"{o.name} did not take your offer.", who=o.name, valence=-0.1, importance=0.4)
        elif tool == "knock" and not (back["tool"] == "open_door" and back["ok"]):
            answer = [o.name, "does not open the door", "act"]
            self.remember(name, f"{o.name} did not open the door.", who=o.name, valence=-0.2, importance=0.4)
        if tool == "knock" and back["tool"] == "open_door" and back["ok"]:
            return                                                     # the visit was reported when the door opened
        self.emit("interaction", type=kind, participants=[name, o.name], place=place, transcript=[first, answer],
                  _captures=[(name, rec["_capture"]), (o.name, back["_capture"])])

    def say(self, speaker, listener, text):
        w = self.world
        self.said[speaker] = (self.said.get(speaker, []) + [text])[-SAID_KEPT:]
        self.remember(speaker, f'You said to {listener}: "{text}"', who=listener)
        self.remember(listener, f'{speaker} said to you: "{text}"', who=speaker, importance=0.4)
        for n in (speaker, listener):
            x = w.villagers[n]
            x.needs["social"] = min(100.0, x.needs["social"] + SOCIAL_PER_LINE)
            x.last["social"] = w.minute
        w.advance(LINE_MINUTES)

    def converse(self, a, b, first, capture=None, before=(), before_captures=()):
        """The bounded exchange that follows a `talk`: the one spoken to answers at once, then the first speaker, up to
        MAX_LINES lines. It ends when someone does anything other than talk back. Whoever is left without an answer
        was ignored."""
        w, lines, speaker, listener = self.world, [*before, [a, first]], b, a
        captures, place = [*before_captures, (a, capture)], w.villagers[a].place
        ended, start = "cap", len(before) + 1
        most = DEPTH[self.level(a, b)][1]        # as they stood when it began
        while len(lines) < most + len(before):
            rec = self.turn(speaker, note=f"{listener} is waiting for your answer.", in_conversation=listener)
            if rec["tool"] == "talk" and rec["ok"] and rec["args"]["to"].strip().lower() == listener.lower():
                lines.append([speaker, rec["args"]["text"]])
                captures.append((speaker, rec.get("_capture")))
                speaker, listener = listener, speaker
                continue
            ended = "left" if len(lines) > start or before else "ignored"
            if rec["tool"] not in ("talk", "wait", "look") and rec["ok"]:      # how it ended is part of what happened
                lines.append(did(rec))
                captures.append((speaker, rec.get("_capture")))
            break
        if ended == "ignored":      # b may still answer later (that starts a conversation); a may not ask again at once
            self.unanswered[(a, b)] = w.minute
        else:
            self.last_talk[frozenset((a, b))] = w.minute
            self.unanswered.pop((b, a), None)
        if ended == "ignored":
            self.remember(a, f"{b} did not answer you.", who=b, valence=-0.3, importance=0.4)
            self.emit("interaction", type="ignored", participants=[a, b], transcript=lines, by=b, place=place, _captures=captures)
        else:
            self.emit("interaction", type="conversation", participants=[a, b], transcript=lines, ended=ended, place=place,
                      _captures=captures)
        return lines

    # ---------- the rotation ----------
    def awake(self):
        return [n for n, v in self.world.villagers.items() if not v.retired and not v.asleep and n in self.minds]

    def step(self):
        """The next villager's turn; when the round is complete, time moves on. Returns the turn's record (None when
        everyone was asleep and only time passed)."""
        w = self.world
        if self.cursor >= len(self.order):
            day = w.day
            woke = w.advance(w.minutes_per_turn if self.awake() else 30)   # with everyone asleep the night goes faster
            for n in woke:
                self.remember(n, "You woke up.")
                self.emit("wake", name=n)
            if w.day != day:
                self.emit("day", number=w.day)
            self.order, self.cursor = self.awake(), 0
            if not self.order:
                return None
        name = self.order[self.cursor]
        self.cursor += 1
        if w.villagers[name].asleep or w.villagers[name].retired:
            return None
        return self.turn(name)

    def run(self, minutes=None, turns=None, until=None):
        """Runs until the clock has advanced `minutes`, or `turns` turns were taken, or until() is true."""
        end = self.world.minute + minutes if minutes else None
        start = self.turns
        while not self.paused:
            if end is not None and self.world.minute >= end:
                break
            if turns is not None and self.turns - start >= turns:
                break
            if until is not None and until():
                break
            self.step()
            for fn in list(self.between):
                fn()

    # ---------- saving ----------
    def state(self):
        w = self.world
        return {"seed": w.seed, "minutes_per_turn": w.minutes_per_turn, "minute": w.minute, "garden": w.garden, "pond": w.pond, "stock": dict(w.stock), "fire_until": w.fire_until,
                "rng": list(w.rng.getstate()[1]), "rng_pos": w.rng.getstate()[2], "sim_rng": list(self.rng.getstate()[1]),
                "proposals": [[a, b, m] for (a, b), m in w.proposals.items()], "artworks": w.artworks, "market": dict(w.market), "dates": dict(w.dates),
                "said": self.said, "want_day": self._want_day,
                "last_talk": [[*sorted(k), m] for k, m in self.last_talk.items()], "turns": self.turns,
                "unanswered": [[a, b, m] for (a, b), m in self.unanswered.items()],
                "order": self.order, "cursor": self.cursor,
                "villagers": [{k: ([[c[0], [list(kv) for kv in c[1]]] for c in x] if k == "recent_calls" else list(x) if isinstance(x, tuple) else x)
                               for k, x in vars(v).items()} for v in w.villagers.values()]}

    def restore(self, s):
        from .state import Villager
        w = self.world
        w.seed, w.minutes_per_turn, w.minute, w.garden, w.pond = s["seed"], s["minutes_per_turn"], s["minute"], s["garden"], s["pond"]
        w.stock.update(s.get("stock") or {})
        w.fire_until = s.get("fire_until", 0)
        w.artworks, self.said = list(s.get("artworks") or []), dict(s.get("said") or {})
        w.market, w.dates = dict(s.get("market") or {}), dict(s.get("dates") or {})
        self._want_day = dict(s.get("want_day") or {})
        w.rng.setstate((3, tuple(s["rng"]), s["rng_pos"]))
        self.rng.setstate((3, tuple(s["sim_rng"]), None))
        w.proposals = {(a, b): m for a, b, m in s["proposals"]}
        self.last_talk = {frozenset((a, b)): m for a, b, m in s["last_talk"]}
        self.unanswered = {(a, b): m for a, b, m in s.get("unanswered", [])}
        self.turns, self.order, self.cursor = s["turns"], s["order"], s["cursor"]
        w.villagers = {}
        for d in s["villagers"]:
            d = dict(d)
            d["parents"] = tuple(d.get("parents") or ())
            d["recent_calls"] = [(c[0], tuple(tuple(kv) for kv in c[1])) for c in d.get("recent_calls") or []]
            v = Villager(**d)
            if not v.bedtime:                    # a save from before bedtimes
                from .state import BEDTIMES
                v.bedtime = w.rng.choice(BEDTIMES)
            w.villagers[v.name] = v


def new_world(names_species, seed=0, minutes_per_turn=10):
    """A fresh village: every villager at home with needs that differ a little, so the first morning is not six
    identical turns."""
    w = World(seed=seed, minutes_per_turn=minutes_per_turn)
    for name, species in names_species:
        v = w.add(name, species)
        for n in NEEDS:
            v.needs[n] = float(w.rng.randint(55, 90))
        v.needs["hunger"] = float(w.rng.randint(35, 60))
    return w
