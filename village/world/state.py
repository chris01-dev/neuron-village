"""The village itself: a tile map, the clock, each villager's needs and belongings, and what every tool does.

Nothing here knows about language models. A villager is a record; a tool call is (name, arguments) and comes back as a
short factual sentence. The same code runs under the scheduler with real models and in the tests with scripted
villagers.

Map: 30 x 20 tiles of 16 px. Places are rectangles on it; a villager stands on a tile of the place it is at (the
front end draws that; headless runs only need the place). Six homes, one per villager slot, each with a bed.

Needs run from 0 (empty) to 100 (full) and fall with time. Food has to be gathered (vegetables in the garden, fish
at the pond) and is worth much more cooked, and most cooked from both kinds, so villagers have reasons to trade.
"""
import random
from dataclasses import dataclass, field

from .tools import PLACES

W, H, TILE = 30, 20, 16
# place -> (x, y, w, h) in tiles. "home" is drawn six times: HOMES[slot].
AREAS = {"kitchen": (12, 2, 5, 4), "garden": (20, 2, 8, 5), "well": (14, 9, 2, 2), "plaza": (10, 8, 10, 5),
         "playground": (2, 12, 7, 6), "pond": (21, 12, 7, 6)}
HOMES = [(1, 1, 3, 3), (5, 1, 3, 3), (1, 6, 3, 3), (5, 6, 3, 3), (12, 15, 3, 3), (16, 15, 3, 3)]

NEEDS = ("hunger", "energy", "social", "fun", "hygiene")
DECAY = {"hunger": 4.0, "energy": 5.0, "social": 4.5, "fun": 3.0, "hygiene": 2.0}   # points lost per hour awake
ASLEEP = {"hunger": 2.0, "energy": -12.0, "social": 0.5, "fun": 0.5, "hygiene": 1.0}   # per hour asleep (energy rises)
FOOD = {"vegetable": 18, "fish": 22, "meal": 42, "stew": 65}                         # hunger restored
RAW = ("vegetable", "fish")
DAY_START, NIGHT_START = 6 * 60, 21 * 60       # minutes of the day: it is dark from 21:00 to 06:00
NAP_UNDER = 60                                  # by day a villager can only sleep when its energy is under this
WAKE_AT = 90                                    # a sleeper wakes when its energy is back to this (or at dawn)
HIDE_TURNS = 8                                  # turns a looped-on tool is not offered
REPEAT_LIMIT = 3                                # the same tool and arguments this many times in a row is blocked


def area_of(villager):
    return HOMES[villager.slot] if villager.place == "home" else AREAS[villager.place]


@dataclass
class Villager:
    name: str
    species: str
    slot: int                                   # which home is its own
    place: str = "home"
    needs: dict = field(default_factory=lambda: {n: 80.0 for n in NEEDS})
    carries: dict = field(default_factory=dict)             # item -> count
    asleep: bool = False
    last: dict = field(default_factory=dict)                # need -> minute it was last tended (clock minutes)
    recent_calls: list = field(default_factory=list)        # the last tool calls, for the repeat block
    x: int = 0                                              # tile position, for the front end
    y: int = 0
    facing: str = "down"
    born: int = 0                                           # village day it arrived
    parents: tuple = ()
    retired: bool = False
    hidden: dict = field(default_factory=dict)             # tool -> turns it is still not offered (after a loop on it)
    failed: dict = field(default_factory=dict)             # tool -> how many times in a row the world refused it

    def has(self, item):
        return self.carries.get(item, 0) > 0

    def take(self, item, n=1):
        self.carries[item] = self.carries.get(item, 0) + n

    def drop(self, item, n=1):
        self.carries[item] -= n
        if self.carries[item] <= 0:
            del self.carries[item]

    def carrying(self):
        return ", ".join(f"{n} {item}{'s' if n > 1 and not item.endswith('h') else ''}" for item, n in sorted(self.carries.items())) or "nothing"


class World:
    def __init__(self, seed=0, minutes_per_turn=10):
        self.rng = random.Random(seed)
        self.seed, self.minutes_per_turn = seed, minutes_per_turn
        self.minute = DAY_START                 # minutes since day 1, 00:00; the village starts at 06:00 on day 1
        self.villagers = {}                     # name -> Villager, in turn order
        self.garden, self.pond = 8, 5           # food waiting to be gathered; both grow back
        self.proposals = {}                     # (from, to) -> minute of the proposal
        self.events = []                        # (minute, kind, who, text): the factual record of the last while

    # ---------- time ----------
    @property
    def day(self):
        return self.minute // 1440 + 1

    @property
    def clock(self):
        return self.minute % 1440

    def is_night(self):
        return self.clock >= NIGHT_START or self.clock < DAY_START

    def time_text(self):
        part = "night" if self.is_night() else "morning" if self.clock < 720 else "afternoon" if self.clock < 1080 else "evening"
        return f"Day {self.day}, {self.clock // 60:02d}:{self.clock % 60:02d} ({part})"

    def advance(self, minutes):
        """Time passes for everyone: needs fall (or, asleep, energy rises), food grows back, sleepers wake."""
        woke = []
        self.minute += minutes
        hours = minutes / 60.0
        for v in self.villagers.values():
            if v.retired:
                continue
            rates = ASLEEP if v.asleep else DECAY
            for n in NEEDS:
                v.needs[n] = min(100.0, max(0.0, v.needs[n] - rates[n] * hours))
            if v.asleep and (v.needs["energy"] >= WAKE_AT or (DAY_START <= self.clock < DAY_START + minutes)):
                v.asleep = False
                v.last["energy"] = self.minute
                woke.append(v.name)
        if self.rng.random() < hours * 0.8:
            self.garden = min(12, self.garden + 1)
        if self.rng.random() < hours * 0.5:
            self.pond = min(8, self.pond + 1)
        return woke

    # ---------- who is where ----------
    def add(self, name, species, slot=None, **kw):
        slot = len([v for v in self.villagers.values() if not v.retired]) if slot is None else slot
        v = Villager(name, species, slot, **kw)
        v.last = {n: self.minute for n in NEEDS}
        self.villagers[name] = v
        self.place_on_tile(v)
        return v

    def place_on_tile(self, v):
        """Where in its place the villager stands (for the front end): any tile, but on the shore at the pond, beside
        the well, and off the bed's corner at home."""
        x, y, w, h = area_of(v)
        tiles = [(i, j) for i in range(x, x + w) for j in range(y, y + h)]
        if v.place == "pond":       # the water is an ellipse inside the rectangle: stand on the shore around it
            cx, cy = x + w / 2, y + h / 2
            tiles = [(i, j) for i in range(max(0, x - 1), min(W, x + w + 1)) for j in range(max(0, y - 1), min(H, y + h + 1))
                     if ((i + 0.5 - cx) / (w / 2)) ** 2 + ((j + 0.5 - cy) / (h / 2)) ** 2 > 1.2]
        elif v.place == "well":
            tiles = [(x - 1, y + 1), (x + w, y + 1), (x, y + h), (x + 1, y + h)]
        elif v.place == "plaza":
            wx, wy, ww, wh = AREAS["well"]
            tiles = [(i, j) for i, j in tiles if not (wx - 1 <= i <= wx + ww and wy - 1 <= j <= wy + wh)]
        elif v.place == "home":
            tiles = [(i, j) for i, j in tiles if (i, j) != (x, y)] if not v.asleep else [(x, y + 1)]
        v.x, v.y = tiles[self.rng.randrange(len(tiles))]

    def here(self, v, awake_only=False):
        """The other villagers at the same place (homes are private: only the owner is ever at its home)."""
        if v.place == "home":
            return []
        return [o for o in self.villagers.values() if o is not v and not o.retired and o.place == v.place and not (awake_only and o.asleep)]

    def since(self, v, need):
        """Hours since a need was last tended."""
        return max(0.0, (self.minute - v.last.get(need, self.minute)) / 60.0)

    def log(self, kind, who, text):
        self.events.append((self.minute, kind, who, text))
        if len(self.events) > 2000:
            del self.events[:500]

    # ---------- the tools ----------
    def blocked(self, v, name, args):
        """Loop prevention: the same tool with the same arguments REPEAT_LIMIT times in a row is not carried out again."""
        call = (name, tuple(sorted(args.items())))
        streak = 0
        for c in reversed(v.recent_calls):
            if c != call:
                break
            streak += 1
        v.recent_calls = (v.recent_calls + [call])[-8:]
        if streak >= REPEAT_LIMIT - 1 and not args:      # the third time in a row: the tool is put away for a while
            v.hidden[name] = HIDE_TURNS
        return streak >= REPEAT_LIMIT

    def offered(self, v, tools):
        """The tools a villager is offered this turn: all of them, except one it has just looped on (the same call
        with no arguments three times in a row), which stays away for its next HIDE_TURNS turns. In the first
        headless runs a villager called `wait` 35 times in 41 turns with the block's message in front of it, and,
        once `wait` was put away, spoke 108 times in a day to a villager who was not there (a different line each
        time, so no repeat): a tool the world has refused three times running is put away as well."""
        gone = {t for t, n in v.hidden.items() if n > 0}
        v.hidden = {t: n - 1 for t, n in v.hidden.items() if n > 1}
        return [t for t in tools if t["function"]["name"] not in gone] if gone else tools

    def act(self, v, name, args):
        """Carries out one tool call for villager v. Returns (ok, the short factual result). `talk` is handled by the
        scheduler (it needs the other villager's turn); here it is only checked."""
        if self.blocked(v, name, args):
            return False, f"You have done exactly that {REPEAT_LIMIT} times in a row. Nothing happened. Do something else."
        fn = getattr(self, "_" + name)
        ok, text = fn(v, **args)
        if ok:
            self.log(name, v.name, text)
            v.failed.pop(name, None)
        else:       # the same tool refused three times running, whatever its arguments: put away for a while too
            v.failed[name] = v.failed.get(name, 0) + 1
            if v.failed[name] >= REPEAT_LIMIT:
                v.hidden[name], v.failed[name] = HIDE_TURNS, 0
        return ok, text

    def _move_to(self, v, place):
        if place not in PLACES:
            return False, f"There is no place called {place}."
        if place == v.place:
            return False, f"You are already at the {place}." if place != "home" else "You are already at home."
        v.place = place
        self.place_on_tile(v)
        others = self.here(v)
        seen = f" {', '.join(o.name for o in others)} {'is' if len(others) == 1 else 'are'} here." if others else " Nobody else is here."
        return True, (f"You walked to the {place}." if place != "home" else "You walked home.") + seen

    def _look(self, v):
        bits = {"kitchen": "There is a stove for cooking.", "garden": f"{self.garden} vegetables are ripe." if self.garden else "Nothing is ripe.",
                "well": "The water is clean.", "plaza": "There are benches.", "playground": "There is a swing and a ball.",
                "pond": f"Fish are jumping ({self.pond})." if self.pond else "The water is still.", "home": "Your bed is here."}[v.place]
        others = self.here(v)
        who = ", ".join(o.name + (" (asleep)" if o.asleep else "") for o in others) or "nobody else"
        return True, f"You are at {'home' if v.place == 'home' else 'the ' + v.place}. {bits} Here: {who}. You carry: {v.carrying()}."

    def _eat(self, v, item):
        item = item.lower().rstrip("s") if item.lower().rstrip("s") in FOOD else item.lower()
        if item not in FOOD or not v.has(item):
            return False, f"You do not carry any {item}. You carry: {v.carrying()}."
        v.drop(item)
        v.needs["hunger"] = min(100.0, v.needs["hunger"] + FOOD[item])
        v.last["hunger"] = self.minute
        return True, f"You ate a {item}. Hunger is now {v.needs['hunger']:.0f}."

    def _gather(self, v):
        if v.place == "garden":
            if not self.garden:
                return False, "Nothing in the garden is ripe yet."
            n = min(self.garden, 2)
            self.garden -= n
            v.take("vegetable", n)
            return True, f"You picked {n} vegetable{'s' if n > 1 else ''}."
        if v.place == "pond":
            if not self.pond or self.rng.random() < 0.3:
                return False, "You fished for a while and caught nothing."
            self.pond -= 1
            v.take("fish")
            return True, "You caught a fish."
        return False, "There is nothing to gather here. Vegetables grow in the garden; fish are in the pond."

    def _cook(self, v):
        if v.place != "kitchen":
            return False, "You can only cook in the kitchen."
        veg, fish = v.carries.get("vegetable", 0), v.carries.get("fish", 0)
        if veg + fish == 0:
            return False, "You have no raw food to cook."
        stews = min(veg, fish)
        made = []
        if stews:
            v.drop("vegetable", stews)
            v.drop("fish", stews)
            v.take("stew", stews)
            made.append(f"{stews} stew{'s' if stews > 1 else ''}")
        rest = (veg - stews) + (fish - stews)
        if rest:
            for item in RAW:
                if v.has(item):
                    v.drop(item, v.carries[item])
            v.take("meal", rest)
            made.append(f"{rest} meal{'s' if rest > 1 else ''}")
        return True, f"You cooked {' and '.join(made)}."

    def _sleep(self, v):
        if v.place != "home":
            return False, "You can only sleep in your bed at home."
        if v.needs["energy"] >= (WAKE_AT if self.is_night() else NAP_UNDER):
            return False, "You are not tired."
        v.asleep = True
        self.place_on_tile(v)                   # into bed
        return True, "You went to sleep."

    def _wash(self, v):
        if v.place not in ("well", "pond"):
            return False, "You can wash at the well or at the pond."
        v.needs["hygiene"] = 100.0
        v.last["hygiene"] = self.minute
        return True, "You washed. Hygiene is now 100."

    def _play(self, v):
        if v.place not in ("playground", "pond"):
            return False, "You can play at the playground or at the pond."
        friends = self.here(v, awake_only=True)
        v.needs["fun"] = min(100.0, v.needs["fun"] + (45 if friends else 30))
        v.last["fun"] = self.minute
        if friends:
            v.needs["social"] = min(100.0, v.needs["social"] + 8)
        return True, f"You played{' near ' + friends[0].name if friends else ''}. Fun is now {v.needs['fun']:.0f}."

    def _talk(self, v, to, text):
        o = self.find(v, to)
        if o is None:
            return False, f"{to} is not here." + self._whom(v)
        if o.asleep:
            return False, f"{o.name} is asleep."
        return True, o.name

    def _give(self, v, to, item):
        o = self.find(v, to)
        if o is None:
            return False, f"{to} is not here." + self._whom(v)
        item = item.lower().rstrip("s") if item.lower().rstrip("s") in v.carries else item.lower()
        if not v.has(item):
            return False, f"You do not carry any {item}. You carry: {v.carrying()}."
        v.drop(item)
        o.take(item)
        return True, f"You gave {o.name} a {item}."

    def _propose_family(self, v, to):
        o = self.find(v, to)
        if o is None:
            return False, f"{to} is not here." + self._whom(v)
        self.proposals[(v.name, o.name)] = self.minute
        return True, f"You proposed starting a family to {o.name}."

    def _wait(self, v):
        return True, "You waited."

    def find(self, v, name):
        name = str(name).strip().lower()
        return next((o for o in self.here(v) if o.name.lower() == name), None)

    def _whom(self, v):
        others = self.here(v, awake_only=True)
        return f" Here: {', '.join(o.name for o in others)}." if others else " Nobody else is here."
