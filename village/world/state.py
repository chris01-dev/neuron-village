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

from .layout import BEDS, HOME_TILES, OBJECTS, STANDING, TILE, H, W  # noqa: F401  (the ground plan lives in layout.py)
from .layout import AREAS, HOMES  # noqa: F401
from .tools import PLACES

NEEDS = ("hunger", "energy", "social", "fun", "hygiene")
DECAY = {"hunger": 4.0, "energy": 5.0, "social": 4.5, "fun": 3.0, "hygiene": 2.0}   # points lost per hour awake
ASLEEP = {"hunger": 2.0, "energy": -12.0, "social": 0.5, "fun": 0.5, "hygiene": 1.0}   # per hour asleep (energy rises)
FOOD = {"vegetable": 18, "fish": 22, "apple": 14, "berry": 9, "mushroom": 12, "meal": 42, "pie": 50, "stew": 65}   # hunger restored
RAW = ("vegetable", "fish", "mushroom")        # cook into meals (a vegetable and a fish into a stew); apples bake into pies
STOCK = {"apple": (6, 10, 0.6), "berry": (5, 8, 0.5), "mushroom": (3, 6, 0.3), "wood": (8, 12, 0.7), "flower": (8, 12, 0.6)}   # start, most, regrowth an hour
FIRE_HOURS = 3                                  # how long the campfire burns on one piece of wood
DAY_START, NIGHT_START = 6 * 60, 21 * 60       # minutes of the day: it is dark from 21:00 to 06:00
NAP_UNDER = 60                                  # by day a villager can only sleep when its energy is under this
WAKE_AT = 90                                    # a sleeper wakes when its energy is back to this (or at dawn)
HIDE_TURNS = 8                                  # turns a looped-on tool is not offered
REPEAT_LIMIT = 3                                # the same tool and arguments this many times in a row is blocked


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
        self.stock = {k: v[0] for k, v in STOCK.items()}     # what else waits to be gathered
        self.fire_until = 0                     # the campfire burns until this minute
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
        for k, (_, most, rate) in STOCK.items():
            if self.rng.random() < hours * rate:
                self.stock[k] = min(most, self.stock[k] + 1)
        return woke

    # ---------- who is where ----------
    def add(self, name, species, slot=None, **kw):
        slot = len([v for v in self.villagers.values() if not v.retired]) if slot is None else slot
        v = Villager(name, species, slot, **kw)
        v.last = {n: self.minute for n in NEEDS}
        self.villagers[name] = v
        self.place_on_tile(v)
        return v

    def place_on_tile(self, v, near=None):
        """Where in its place the villager stands (for the front end): a tile of the place that can be walked to
        (layout.STANDING); in bed when asleep; next to an object it is using."""
        if near is not None:
            ox, oy = OBJECTS[near]["tile"]
            spots = [t for t in ([(ox, oy)] if not OBJECTS[near]["solid"] else [(ox, oy + 1), (ox + 1, oy), (ox - 1, oy), (ox, oy - 1)])
                     if t in set(STANDING[v.place])]
            if spots:
                v.x, v.y = spots[0]
                return
        if v.place == "home":
            tiles = [BEDS[v.slot % len(BEDS)]] if v.asleep else [t for t in HOME_TILES[v.slot % len(HOME_TILES)] if t != BEDS[v.slot % len(BEDS)]]
        else:
            tiles = STANDING[v.place]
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
        k = self.stock
        bits = {"kitchen": "There is a stove for cooking.", "garden": f"{self.garden} vegetables are ripe." if self.garden else "Nothing is ripe.",
                "well": "The water is clean.", "plaza": "The village meets here.", "playground": "A place to play.",
                "pond": f"Fish are jumping ({self.pond})." if self.pond else "The water is still.", "home": "Your bed is here.",
                "orchard": f"{k['apple']} apples hang within reach." if k["apple"] else "No apples are ripe.",
                "forest": f"There is wood ({k['wood']}), and there are berries ({k['berry']}) and mushrooms ({k['mushroom']}).",
                "meadow": f"{k['flower']} flowers are in bloom." if k["flower"] else "Nothing is in bloom.",
                "library": "It is quiet here.", "workshop": "It smells of wood shavings.",
                "campfire": "The fire is burning." if self.fire_until > self.minute else "The fire is out."}[v.place]
        things = [o for o, d in OBJECTS.items() if d["place"] == v.place]
        use = f" You can use: {', '.join(things)}." if things else ""
        others = self.here(v)
        who = ", ".join(o.name + (" (asleep)" if o.asleep else "") for o in others) or "nobody else"
        return True, f"You are at {'home' if v.place == 'home' else 'the ' + v.place}. {bits}{use} Here: {who}. You carry: {v.carrying()}."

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
        if v.place == "orchard":
            if not self.stock["apple"]:
                return False, "No apples are ripe yet."
            n = min(self.stock["apple"], 2)
            self.stock["apple"] -= n
            v.take("apple", n)
            return True, f"You picked {n} apple{'s' if n > 1 else ''}."
        if v.place == "forest":
            have = [k for k in ("wood", "berry", "mushroom") if self.stock[k]]
            if not have:
                return False, "You searched the forest and found nothing."
            what = self.rng.choice(have)
            self.stock[what] -= 1
            v.take(what)
            return True, "You collected a piece of wood." if what == "wood" else f"You found a {what}."
        if v.place == "meadow":
            if not self.stock["flower"]:
                return False, "Nothing is in bloom."
            self.stock["flower"] -= 1
            v.take("flower")
            return True, "You picked a flower."
        return False, ("There is nothing to gather here. Vegetables grow in the garden, apples in the orchard, flowers in the meadow; "
                       "fish are in the pond; wood, berries and mushrooms are in the forest.")

    def _cook(self, v):
        if v.place != "kitchen":
            return False, "You can only cook in the kitchen."
        veg, fish = v.carries.get("vegetable", 0), v.carries.get("fish", 0)
        apples, rest = v.carries.get("apple", 0), v.carries.get("mushroom", 0)
        if veg + fish + apples + rest == 0:
            return False, "You have no raw food to cook."
        made = []
        stews = min(veg, fish)
        meals = (veg - stews) + (fish - stews) + rest
        for item in ("vegetable", "fish", "mushroom", "apple"):
            if v.has(item):
                v.drop(item, v.carries[item])
        for item, n in (("stew", stews), ("meal", meals), ("pie", apples)):
            if n:
                v.take(item, n)
                made.append(f"{n} {item}{'s' if n > 1 else ''}")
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
        if v.place not in ("playground", "pond", "meadow"):
            return False, "You can play at the playground, at the pond or in the meadow."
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

    def _use(self, v, object):   # noqa: A002  (the tool's argument is called "object")
        name = str(object).strip().lower()
        if name.startswith("the "):
            name = name[4:]
        here = [o for o, d in OBJECTS.items() if d["place"] == v.place]
        if name not in OBJECTS or OBJECTS[name]["place"] != v.place:
            return False, f"There is no {name} here." + (f" Here you can use: {', '.join(here)}." if here else " There is nothing to use here.")
        self.place_on_tile(v, near=name)
        friends = self.here(v, awake_only=True)

        def up(need, by):
            v.needs[need] = min(100.0, v.needs[need] + by)
            v.last[need] = self.minute
        if name == "stove":
            return self._cook(v)
        if name == "bench":
            up("energy", 10)
            if friends:
                up("social", 6)
            return True, f"You sat on the bench{' beside ' + friends[0].name if friends else ''}. Energy is now {v.needs['energy']:.0f}."
        if name == "hammock":
            up("energy", 20)
            return True, f"You rested in the hammock. Energy is now {v.needs['energy']:.0f}."
        if name == "notice board":
            where = [f"{o.name} is {'asleep at home' if o.asleep else 'at home' if o.place == 'home' else 'at the ' + o.place}"
                     for o in self.villagers.values() if o is not v and not o.retired]
            return True, "The notice board says: " + ("; ".join(where) if where else "nobody else lives here") + "."
        if name == "lute":
            up("fun", 22)
            for o in friends:
                o.needs["fun"] = min(100.0, o.needs["fun"] + 10)
            return True, f"You played the lute{' for ' + ', '.join(o.name for o in friends) if friends else ''}. Fun is now {v.needs['fun']:.0f}."
        if name in ("swing", "ball"):
            up("fun", 40 if friends and name == "ball" else 32)
            return True, f"You {'swung on the swing' if name == 'swing' else 'played ball' + (' with ' + friends[0].name if friends else '')}. Fun is now {v.needs['fun']:.0f}."
        if name == "bookshelf":
            up("fun", 26)
            return True, f"You read a book. Fun is now {v.needs['fun']:.0f}."
        if name == "desk":
            v.take("note")
            up("fun", 8)
            return True, "You wrote a note. You can give it to someone."
        if name == "workbench":
            if not v.has("wood"):
                return False, "You need a piece of wood to carve. Wood is in the forest."
            v.drop("wood")
            v.take("toy")
            up("fun", 18)
            return True, "You carved a toy from the wood. You can give it to someone."
        if name == "fire":
            if self.fire_until <= self.minute:
                if not v.has("wood"):
                    return False, "The fire is out. It needs a piece of wood; wood is in the forest."
                v.drop("wood")
                self.fire_until = self.minute + FIRE_HOURS * 60
                return True, "You lit the fire."
            up("fun", 16)
            if friends:
                up("social", 10)
            return True, f"You sat by the fire{' with ' + ', '.join(o.name for o in friends) if friends else ''}. Fun is now {v.needs['fun']:.0f}."
        return False, f"You cannot use the {name}."

    def _wait(self, v):
        return True, "You waited."

    def find(self, v, name):
        name = str(name).strip().lower()
        return next((o for o in self.here(v) if o.name.lower() == name), None)

    def _whom(self, v):
        others = self.here(v, awake_only=True)
        return f" Here: {', '.join(o.name for o in others)}." if others else " Nobody else is here."
