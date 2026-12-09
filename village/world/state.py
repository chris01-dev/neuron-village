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
import re
from dataclasses import dataclass, field

from .layout import BEDS, HOME_TILES, OBJECTS, STANDING, TILE, H, W  # noqa: F401  (the ground plan lives in layout.py)
from .layout import AREAS, HOMES  # noqa: F401
from . import economy as eco
from .tools import PLACES

NEEDS = ("hunger", "energy", "social", "fun", "hygiene")
DECAY = {"hunger": 4.0, "energy": 5.0, "social": 6.5, "fun": 3.0, "hygiene": 2.0}   # points lost per hour awake
ASLEEP = {"hunger": 2.0, "energy": -12.0, "social": 0.5, "fun": 0.5, "hygiene": 1.0}   # per hour asleep (energy rises)
FOOD = {"vegetable": 18, "fish": 22, "apple": 14, "berry": 9, "mushroom": 12, "meal": 42, "pie": 50, "stew": 65, "honey cake": 40}   # hunger restored
RAW = ("vegetable", "fish", "mushroom")        # cook into meals (a vegetable and a fish into a stew); apples bake into pies
STOCK = {"apple": (6, 10, 0.6), "berry": (5, 8, 0.5), "mushroom": (3, 6, 0.3), "wood": (8, 12, 0.7), "flower": (8, 12, 0.6)}   # start, most, regrowth an hour
FIRE_HOURS = 3                                  # how long the campfire burns on one piece of wood
DAY_START, NIGHT_START = 6 * 60, 21 * 60       # minutes of the day: it is dark from 21:00 to 06:00
NAP_UNDER = 60                                  # by day a villager can only sleep when its energy is under this
WAKE_AT = 90                                    # a sleeper wakes when its energy is back to this (or at dawn)
# What one villager can do toward another who is at the same place: action -> (what the doer is told, what the other is
# told, how it reads in a transcript, the needs it moves for both: {need: points}). {o} is the other, {v} the doer.
GESTURES = {
    "wave": ("You waved to {o}.", "{v} waved to you.", "waves to {o}", {"social": 3}),
    "bow": ("You bowed to {o}.", "{v} bowed to you.", "bows to {o}", {"social": 3}),
    "thank": ("You thanked {o}.", "{v} thanked you.", "thanks {o}", {"social": 5}),
    "apologize": ("You apologized to {o}.", "{v} apologized to you.", "apologizes to {o}", {"social": 4}),
    "hug": ("You hugged {o}.", "{v} hugged you.", "hugs {o}", {"social": 10}),
    "comfort": ("You comforted {o}.", "{v} comforted you.", "comforts {o}", {"social": 8}),
    "pat": ("You patted {o} on the back.", "{v} patted you on the back.", "pats {o} on the back", {"social": 5}),
    "cheer": ("You cheered for {o}.", "{v} cheered for you.", "cheers for {o}", {"social": 5, "fun": 5}),
    "high_five": ("You gave {o} a high five.", "{v} gave you a high five.", "gives {o} a high five", {"social": 5, "fun": 5}),
    "dance": ("You danced with {o}.", "{v} danced with you.", "dances with {o}", {"fun": 14, "social": 6}),
    "play_tag": ("You played tag with {o}.", "{v} played tag with you.", "plays tag with {o}", {"fun": 18, "social": 5}),
    "race": ("You raced {o}.", "{v} raced you.", "races {o}", {"fun": 14}),
    "share_meal": ("You shared your food with {o}.", "{v} shared food with you.", "shares food with {o}", {"social": 8}),
    "tease": ("You teased {o}.", "{v} teased you.", "teases {o}", {}),
    "glare": ("You glared at {o}.", "{v} glared at you.", "glares at {o}", {}),
    "push": ("You pushed {o} out of the way.", "{v} pushed you out of the way.", "pushes {o} out of the way", {}),
}
# form -> (where it is made, what it uses up). A tune is played where one stands, on a flute of one's own.
ART = {"painting": ("workshop", None), "sculpture": ("workshop", "wood"), "carving": ("workshop", "wood"), "toy": ("workshop", "wood"),
       "poem": ("library", None), "story": ("library", None), "journal": ("library", None), "song": ("plaza", None),
       "recipe": ("kitchen", None), "arrangement": ("meadow", "flower"), "tune": (None, None)}
DRAWN = ("painting", "sculpture", "carving", "toy", "arrangement")      # what its maker draws; the others are written
BEDTIMES = [20 * 60, 20 * 60 + 30, 21 * 60, 21 * 60 + 30, 22 * 60, 22 * 60 + 30, 23 * 60]   # a new villager's usual bedtime is one of these
BED_DRIFT = 0.25                                # how far a usual bedtime moves toward the hour it really went to bed
IDLE_LIMIT, IDLE_HIDE = 3, 5                    # look or wait this many turns running: both are put away for a few turns
DATE_MIN = 0.25                                 # how much one must like someone to ask them out
COUPLE_AFTER = 3                                # dates after which two villagers are a couple (and may start a family)
# what two villagers do together at each place when one has invited the other there
TOGETHER = {"kitchen": "cooked", "library": "read side by side", "workshop": "built something small", "garden": "picked vegetables",
            "orchard": "picked apples", "forest": "walked among the trees", "meadow": "lay in the grass", "well": "drew water and sat a while",
            "plaza": "sat on the bench", "playground": "played", "pond": "watched the fish", "campfire": "sat by the fire",
            "market": "looked over the stall"}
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
    short: int = 0                                          # the price of what it last could not afford (buying is put away until it has that much)
    skills: dict = field(default_factory=dict)              # place -> turns of work done there
    turns: int = 0                                          # turns taken, and how many of them were about money (for the page)
    money_turns: int = 0
    bedtime: int = 0                                        # minute of the day it usually goes to bed (0: not set yet)
    coins: int = eco.START_COINS
    furniture: list = field(default_factory=list)           # what stands in its home
    wants: list = field(default_factory=list)               # what it would like: names of market goods, or "gift for <name>"
    arrived: int = 0                                        # the minute it came to the place where it is
    idle: int = 0                                           # turns running in which it only looked or waited
    home_of: int = -1                                       # the home it is in when it is a guest (-1: its own)
    knocking: str = ""                                      # whose door it stands at
    seen_art: list = field(default_factory=list)            # ids of the works of art it has looked at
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
        items = ", ".join(f"{n} {item}{'s' if n > 1 and not item.endswith('h') else ''}" for item, n in sorted(self.carries.items()))
        return f"{self.coins} coin{'' if self.coins == 1 else 's'}" + (", " + items if items else " and nothing else")


class World:
    def __init__(self, seed=0, minutes_per_turn=10):
        self.rng = random.Random(seed)
        self.seed, self.minutes_per_turn = seed, minutes_per_turn
        self.minute = DAY_START                 # minutes since day 1, 00:00; the village starts at 06:00 on day 1
        self.villagers = {}                     # name -> Villager, in turn order
        self.stock = {k: v[0] for k, v in STOCK.items()}     # what else waits to be gathered
        self.market = {}                        # what the stall holds that villagers sold to it: item -> how many
        self.invites = {}                       # who was just asked along somewhere -> {"from", "place", "kind"}
        self.dates = {}                         # "A|B" (names in order) -> dates they have been on
        self.feel = lambda a, b: None           # how much a likes b (-1..1), or None: the scheduler puts memory behind this
        self.talked, self.talk_cooldown = {}, 45   # frozenset({a, b}) -> minute their last conversation ended (the scheduler's)
        self.offers = {}                        # who a trade was just offered to -> {"from", "give", "want"}
        self.let_in = []                        # who the last opened door let in
        self.artworks = []                      # everything the villagers have made: {id, by, form, title, about, place, day}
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
            if v.asleep and ((v.needs["energy"] >= WAKE_AT and not self.is_night()) or (DAY_START <= self.clock < DAY_START + minutes)
                             or (v.needs["energy"] >= 100 and (self.clock - v.bedtime) % 1440 >= 480)):
                v.asleep = False
                v.last["energy"] = self.minute
                v.needs["fun"] = min(100.0, v.needs["fun"] + eco.COMFORT_FUN * min(5, len(v.furniture)))   # a furnished home is good to wake in
                woke.append(v.name)
        if self.rng.random() < hours * 0.8:
            self.garden = min(12, self.garden + 1)
        if self.rng.random() < hours * 0.5:
            self.pond = min(8, self.pond + 1)
        held = [k for k, n in self.market.items() if n]
        if held and self.rng.random() < hours * 0.4:            # what the stall holds is slowly sold on
            self.market[self.rng.choice(sorted(held))] -= 1
        for k, (_, most, rate) in STOCK.items():
            if self.rng.random() < hours * rate:
                self.stock[k] = min(most, self.stock[k] + 1)
        return woke

    # ---------- who is where ----------
    def add(self, name, species, slot=None, **kw):
        slot = len([v for v in self.villagers.values() if not v.retired]) if slot is None else slot
        v = Villager(name, species, slot, **kw)
        v.last = {n: self.minute for n in NEEDS}
        if not v.bedtime:
            v.bedtime = self.rng.choice(BEDTIMES)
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
        if v.place == "doorstep":
            o = self.by_name(v.knocking)
            x, y, w, h = HOMES[(o.slot if o else v.slot) % len(HOMES)]
            v.x, v.y = x + w // 2, y + h
            return
        if v.place == "home":
            k = self.host(v) % len(HOME_TILES)
            tiles = [BEDS[k]] if v.asleep else [t for t in HOME_TILES[k] if t != BEDS[k]]
        else:
            tiles = STANDING[v.place]
        v.x, v.y = tiles[self.rng.randrange(len(tiles))]

    def approach(self, v, o):
        """v walks up to o: whoever speaks to someone, or does something toward them, stands next to them."""
        if v.place != o.place or abs(v.x - o.x) + abs(v.y - o.y) == 1:
            return
        tiles = HOME_TILES[self.host(v) % len(HOME_TILES)] if v.place == "home" else STANDING.get(v.place, [])
        taken = {(x.x, x.y) for x in self.villagers.values() if x is not v}
        spots = sorted((abs(t[0] - o.x) + abs(t[1] - o.y), abs(t[0] - v.x) + abs(t[1] - v.y), t) for t in tiles if t not in taken)
        if spots:
            v.x, v.y = spots[0][2]

    def here(self, v, awake_only=False):
        """The other villagers at the same place. A home holds its owner and whoever it has let in; someone at a
        door is alone until the door is opened."""
        if v.place == "doorstep":
            return []
        return [o for o in self.villagers.values() if o is not v and not o.retired and o.place == v.place and not (awake_only and o.asleep)
                and (v.place != "home" or self.host(o) == self.host(v))]

    def host(self, v):
        """Whose home a villager at home is in: the slot of that home."""
        return v.slot if v.home_of < 0 else v.home_of

    def by_name(self, name):
        name = str(name).strip().lower()
        return next((o for o in self.villagers.values() if o.name.lower() == name and not o.retired), None)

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
        if name == "accept":                     # an answer to something new each time: never a loop
            return False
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
        if not any(o is not v and not o.retired and not o.asleep and o.place == "home" and self.host(o) == o.slot for o in self.villagers.values()):
            gone.add("knock")                   # only when someone is awake in their own home
        if v.name not in self.offers and v.name not in self.invites:
            gone.add("accept")
        # Only what can be done here and now is on offer. In one evening four villagers stood together in the kitchen
        # cooking with no food, gathering indoors and eating a lamp: 36 of 92 turns failed, and one line was spoken.
        if not self.here(v, awake_only=True):
            gone |= {"talk", "interact", "invite", "give", "trade", "propose_family"}
        if v.place != "kitchen" or not any(v.has(i) for i in (*RAW, "apple")):
            gone.add("cook")
        if not any(i in FOOD for i in v.carries):
            gone.add("eat")
        if v.place not in ("garden", "pond", "orchard", "forest", "meadow"):
            gone.add("gather")
        if v.place not in ("well", "pond"):
            gone.add("wash")
        if v.place not in ("playground", "pond", "meadow"):
            gone.add("play")
        own = v.place == "home" and self.host(v) == v.slot
        if not own or ((self.clock - v.bedtime) % 1440 >= 480 and v.needs["energy"] >= (WAKE_AT if self.is_night() else NAP_UNDER)):
            gone.add("sleep")
        if not own or not any(o.place == "doorstep" and o.knocking == v.name for o in self.villagers.values()):
            gone.add("open_door")                  # only when a trade has just been offered
        if v.place != "market" or v.coins < max(v.short, min(p for p, _, _ in eco.GOODS.values())):
            gone.add("buy")                     # nothing can be bought with what it has
        if v.place != "market" or not any(i in eco.SELL for i in v.carries):
            gone.add("sell")
        if v.place not in eco.WORKPLACES or v.needs["energy"] < 15:
            gone.add("work")
        if False:
            gone |= {"buy", "sell"}             # only at the market (in the first run with money, seventeen of twenty-one tries to buy were made elsewhere)
        out = []
        for t in tools:
            f = t["function"]
            if f["name"] in gone:
                continue
            if f["name"] == "move_to" and v.place in PLACES and not (v.place == "home" and v.home_of >= 0):
                # the place where it already is is not on offer: a villager was seen calling move_to "home", at home, all morning
                p = f["parameters"]["properties"]["place"]
                t = {**t, "function": {**f, "parameters": {**f["parameters"], "properties": {"place": {**p, "enum": [x for x in p["enum"] if x != v.place]}}}}}
            out.append(t)
        return out

    def act(self, v, name, args):
        """Carries out one tool call for villager v. Returns (ok, the short factual result). `talk` is handled by the
        scheduler (it needs the other villager's turn); here it is only checked."""
        if self.blocked(v, name, args):
            return False, f"You have done exactly that {REPEAT_LIMIT} times in a row. Nothing happened. Do something else."
        fn = getattr(self, "_" + name)
        ok, text = fn(v, **args)
        v.turns += 1
        v.money_turns += name in eco.MONEY_TOOLS
        v.idle = v.idle + 1 if name in ("look", "wait") else 0
        if v.idle >= IDLE_LIMIT:
            v.hidden["look"], v.hidden["wait"], v.idle = max(IDLE_HIDE, v.hidden.get("look", 0)), max(IDLE_HIDE, v.hidden.get("wait", 0)), 0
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
        if place == v.place and not (place == "home" and v.home_of >= 0):
            return False, f"You are already at the {place}." if place != "home" else "You are already at home."
        v.place, v.home_of, v.knocking, v.arrived = place, -1, "", self.minute
        self.place_on_tile(v)
        others = self.here(v)
        seen = f" {', '.join(o.name for o in others)} {'is' if len(others) == 1 else 'are'} here." if others else " Nobody else is here."
        return True, (f"You walked to the {place}." if place != "home" else "You walked home.") + seen

    def _look(self, v):
        k = self.stock
        if v.place == "doorstep":
            return True, f"You are at {v.knocking}'s door. It is closed. You carry: {v.carrying()}."
        bits = {"kitchen": "There is a stove for cooking.", "garden": f"{self.garden} vegetables are ripe." if self.garden else "Nothing is ripe.",
                "well": "The water is clean.", "plaza": "The village meets here.", "playground": "A place to play.",
                "pond": f"Fish are jumping ({self.pond})." if self.pond else "The water is still.",
                "home": "Your bed is here." if self.host(v) == v.slot else "It is someone else's home.",
                "orchard": f"{k['apple']} apples hang within reach." if k["apple"] else "No apples are ripe.",
                "forest": f"There is wood ({k['wood']}), and there are berries ({k['berry']}) and mushrooms ({k['mushroom']}).",
                "meadow": f"{k['flower']} flowers are in bloom." if k["flower"] else "Nothing is in bloom.",
                "library": "It is quiet here.", "workshop": "It smells of wood shavings.",
                "market": "The stall buys what you gather, cook and carve, and sells tools, pastimes, gifts and furniture." + self.stocked(),
                "campfire": "The fire is burning." if self.fire_until > self.minute else "The fire is out."}[v.place]
        if v.place == "home" and self.host(v) == v.slot and v.furniture:
            bits += " In your home: " + ", ".join(v.furniture) + "."
        things = [o for o, d in OBJECTS.items() if d["place"] == v.place]
        art, new = [a for a in self.artworks if a["place"] == v.place][-4:], []
        for a in art:
            if a["id"] not in v.seen_art and a["by"] != v.name:
                v.seen_art.append(a["id"])
                new.append(a)
        if new:
            v.needs["fun"] = min(100.0, v.needs["fun"] + 8 * len(new))
        shown = (" On display: " + "; ".join(f'"{a["title"]}", a {a["form"]} by {a["by"]} about {a["about"][:70]}' for a in art[-2:]) + ".") if art else ""
        knock = [o.name for o in self.villagers.values() if o.place == "doorstep" and o.knocking == v.name]
        shown += f" {', '.join(knock)} {'is' if len(knock) == 1 else 'are'} knocking at your door." if knock and v.place == "home" else ""
        use = f" You can use: {', '.join(things)}." if things else ""
        others = self.here(v)
        who = ", ".join(o.name + (" (asleep)" if o.asleep else "") for o in others) or "nobody else"
        return True, f"You are at {'home' if v.place == 'home' else 'the ' + v.place}. {bits}{use}{shown} Here: {who}. You carry: {v.carrying()}."

    def _eat(self, v, item):
        item = re.sub(r"^(\d+|a|an|one|some|the|my)\s+", "", str(item).strip().lower())      # "2 vegetables" is a vegetable
        item = item.rstrip("s") if item.rstrip("s") in FOOD else item[:-3] + "y" if item.endswith("ies") and item[:-3] + "y" in FOOD else item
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
            n = min(self.garden, 4 if v.has("basket") else 2)
            self.garden -= n
            v.take("vegetable", n)
            return True, f"You picked {n} vegetable{'s' if n > 1 else ''}."
        if v.place == "pond":
            if not self.pond or (self.rng.random() < 0.3 and not v.has("fishing rod")):
                return False, "You fished for a while and caught nothing." + ("" if v.has("fishing rod") or not self.pond else " A fishing rod from the market never fails.")
            n = min(self.pond, 2) if v.has("fishing rod") else 1
            self.pond -= n
            v.take("fish", n)
            if v.has("fishing rod"):
                v.needs["fun"] = min(100.0, v.needs["fun"] + 12)
            return True, "You caught a fish." if n == 1 else f"You caught {n} fish with your fishing rod."
        if v.place == "orchard":
            if not self.stock["apple"]:
                return False, "No apples are ripe yet."
            n = min(self.stock["apple"], 4 if v.has("basket") else 2)
            self.stock["apple"] -= n
            v.take("apple", n)
            return True, f"You picked {n} apple{'s' if n > 1 else ''}."
        if v.place == "forest":
            have = [k for k in ("wood", "berry", "mushroom") if self.stock[k]]
            if not have:
                return False, "You searched the forest and found nothing."
            what = self.rng.choice(have)
            n = min(self.stock[what], 2 if v.has("basket") else 1)
            self.stock[what] -= n
            v.take(what, n)
            if n > 1:
                return True, f"You filled your basket: {n} {'pieces of wood' if what == 'wood' else what + ('ies' if what == 'berry' else 's')}.".replace("berryies", "berries")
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
        if v.place != "home" or self.host(v) != v.slot:
            return False, "You can only sleep in your bed at home."
        past = (self.clock - v.bedtime) % 1440 < 480           # within eight hours after its usual bedtime
        if not past and v.needs["energy"] >= (WAKE_AT if self.is_night() else NAP_UNDER):
            return False, "You are not tired."
        if self.clock >= 18 * 60 or self.clock < 4 * 60:       # a night's sleep (not a nap): the habit follows what was done
            real = self.clock + (1440 if self.clock < 4 * 60 else 0)
            usual = v.bedtime + (1440 if v.bedtime < 4 * 60 else 0)
            v.bedtime = int(round((usual + BED_DRIFT * (real - usual)) / 10) * 10) % 1440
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

    def _interact(self, v, to, action):
        o = self.find(v, to)
        if o is None:
            return False, f"{to} is not here." + self._whom(v)
        if o.asleep:
            return False, f"{o.name} is asleep."
        action = str(action).strip().lower().replace(" ", "_")
        if action not in GESTURES:
            return False, f"You can: {', '.join(GESTURES)}."
        if action == "share_meal":
            food = next((i for i in ("stew", "pie", "meal", "apple", "vegetable", "fish", "berry", "mushroom") if v.carries.get(i, 0) >= 1), None)
            if food is None:
                return False, "You carry no food to share."
            v.drop(food)
            for x in (v, o):
                x.needs["hunger"] = min(100.0, x.needs["hunger"] + FOOD[food] * 0.6)
                x.last["hunger"] = self.minute
        if action == "push":       # the one pushed ends up a tile away
            spots = [t for t in STANDING.get(o.place, []) if abs(t[0] - o.x) + abs(t[1] - o.y) == 1 and t != (v.x, v.y)]
            if spots:
                v.x, v.y = o.x, o.y
                o.x, o.y = spots[self.rng.randrange(len(spots))]
        for need, by in GESTURES[action][3].items():
            for x in (v, o):
                x.needs[need] = min(100.0, x.needs[need] + by)
                x.last[need] = self.minute
        return True, GESTURES[action][0].format(o=o.name)

    def outing(self, a, b, place, kind="outing"):
        """a and b go to a place and do something there together (b accepted a's invitation). Returns what they did."""
        for x in (a, b):
            if x.place != place:
                x.place, x.home_of, x.knocking, x.arrived = place, -1, "", self.minute
                self.place_on_tile(x)
            x.needs["fun"] = min(100.0, x.needs["fun"] + (30 if kind == "date" else 22))
            x.needs["social"] = min(100.0, x.needs["social"] + (25 if kind == "date" else 18))
            x.last["fun"] = x.last["social"] = self.minute
        self.approach(b, a)
        if kind == "date":
            key = "|".join(sorted((a.name, b.name)))
            self.dates[key] = self.dates.get(key, 0) + 1
        return TOGETHER.get(place, "spent a while")

    def _invite(self, v, to, place, **kw):
        o = self.find(v, to)
        if o is None:
            return False, f"{to} is not here." + self._whom(v)
        if place not in PLACES or place == "home":
            return False, f"You can invite someone to: {', '.join(p for p in PLACES if p != 'home')}."
        if o.asleep:
            return False, f"{o.name} is asleep."
        kind = "date" if str(kw.get("as", "")).strip().lower() == "date" else "outing"
        if kind == "date" and (self.feel(v.name, o.name) or 0.0) < DATE_MIN:
            return False, f"You and {o.name} are not close enough for a date yet. That comes with getting on well over time; an outing can be asked of anyone."
        self.invites[o.name] = {"from": v.name, "place": place, "kind": kind}
        return True, (f"You asked {o.name} out on a date, to the {place}." if kind == "date" else f"You asked {o.name} to come to the {place} with you.")

    def _knock(self, v, on):
        o = self.by_name(on)
        if o is None or o is v:
            return False, f"There is no villager called {on}."
        if o.place != "home" or self.host(o) != o.slot:
            return False, f"{o.name} is not at home."
        if o.asleep:
            return False, f"{o.name} is asleep at home."
        if v.place == "home" and self.host(v) == o.slot:
            return False, f"You are already inside {o.name}'s home."
        v.place, v.knocking, v.home_of = "doorstep", o.name, -1
        self.place_on_tile(v)
        return True, f"You went to {o.name}'s home and knocked on the door."

    def _open_door(self, v):
        if v.place != "home" or self.host(v) != v.slot:
            return False, "You are not at your own home."
        guests = [o for o in self.villagers.values() if o.place == "doorstep" and o.knocking == v.name and not o.retired]
        if not guests:
            return False, "Nobody is at your door."
        for o in guests:
            o.place, o.home_of, o.knocking = "home", v.slot, ""
            self.place_on_tile(o)
        self.let_in = [o.name for o in guests]
        return True, f"You opened the door. {', '.join(self.let_in)} came in."

    def _make_art(self, v, form, title, about, words=""):
        form = str(form).strip().lower()
        if form not in ART:
            return False, f"You can make: {', '.join(ART)}."
        where, uses = ART[form]
        if form == "tune":
            if not v.has("flute"):
                return False, "A tune is made on a flute of your own. The market sells one."
            where = v.place if v.place in PLACES else "plaza"
        if form == "painting" and v.has("paints") and v.place in PLACES and v.place != "home":
            where = v.place                         # with paints of one's own a painting is made wherever one stands
        if uses and not v.has(uses):
            return False, f"A {form} takes a {'piece of wood. Wood is in the forest' if uses == 'wood' else 'flower. Flowers grow in the meadow'}."
        went = ""
        if v.place != where:                        # going there is part of making it: villagers spoke of paintings for hours and never set out
            v.place, v.home_of, v.knocking, v.arrived = where, -1, "", self.minute
            self.place_on_tile(v)
            went = f"You went to the {where}. "
        title, about = " ".join(str(title).split())[:80], " ".join(str(about).split())[:200]
        if len(title) < 2 or len(about) < 4:
            return False, "A work needs a title and what it is about."
        plain = lambda t: re.sub(r"[^a-z0-9]+", "", t.lower())   # noqa: E731
        if any(plain(a["title"]) == plain(title) for a in self.artworks):
            return False, f'There is already a work called "{title}". Make something of your own.'
        if uses:
            v.drop(uses)
        art = {"id": len(self.artworks) + 1, "by": v.name, "form": form, "title": title, "about": about, "place": where, "day": self.day,
               "minute": self.minute, "words": " ".join(str(words).split())[:500] if form not in DRAWN else ""}
        self.artworks.append(art)
        v.needs["fun"] = min(100.0, v.needs["fun"] + (45 if form == "painting" and v.has("paints") else 30))
        v.last["fun"] = self.minute
        return True, went + f'You made a {form}, "{title}", about {about}. It is on display at the {where}.'

    def _give(self, v, to, item):
        o = self.find(v, to)
        if o is None:
            return False, f"{to} is not here." + self._whom(v)
        what, n = eco.amount(item)
        if what == "coins":
            if n < 1 or v.coins < n:
                return False, f"You do not have {n} coins. You have {v.coins}."
            v.coins -= n
            o.coins += n
            return True, f"You gave {o.name} {n} coin{'' if n == 1 else 's'}."
        item = what.rstrip("s") if what.rstrip("s") in v.carries else what
        if not v.has(item):
            return False, f"You do not carry any {item}. You carry: {v.carrying()}."
        v.drop(item)
        o.take(item)
        if item in eco.GIFTS or item in ("flower", "toy", "note"):
            o.needs["fun"] = min(100.0, o.needs["fun"] + eco.GIFT_FUN)
        if f"gift for {o.name}" in v.wants and item in eco.GIFTS:
            v.wants.remove(f"gift for {o.name}")
            v.needs["fun"] = min(100.0, v.needs["fun"] + eco.WANT_FUN)
        return True, f"You gave {o.name} a {item}."

    # ---------- money ----------
    def _work(self, v):
        if v.place not in eco.WORKPLACES:
            return False, f"There is work at: {', '.join(eco.WORKPLACES)}."
        if v.needs["energy"] < 15:
            return False, "You are too tired to work."
        v.needs["energy"] = max(0.0, v.needs["energy"] - eco.WORK_ENERGY)
        times = v.skills.get(v.place, 0)
        pay = eco.wage(times)
        v.skills[v.place] = times + 1
        v.coins += pay
        self.place_on_tile(v)
        more = " Steady work at one place comes to pay more." if times == 0 else f" As a practised {eco.JOBS[v.place]} you are paid more." if pay > eco.WAGE else ""
        return True, f"You {eco.WORKPLACES[v.place]} and earned {pay} coins. You have {v.coins} coins." + more

    def _sell(self, v, item):
        if v.place != "market":
            return False, "Things are sold at the market."
        item = str(item).strip().lower()
        item = item.rstrip("s") if item.rstrip("s") in eco.SELL else item
        if item not in eco.SELL:
            return False, f"The market buys: {', '.join(eco.SELL)}."
        if not v.has(item):
            return False, f"You do not carry any {item}. You carry: {v.carrying()}."
        n = v.carries[item]                       # all of them at once: one turn at the stall
        got = sum(eco.sell_price(item, self.market.get(item, 0) + k) for k in range(n))      # each one more is worth a little less
        v.drop(item, n)
        self.market[item] = self.market.get(item, 0) + n
        v.coins += got
        glut = " The stall has plenty of those now and pays less for them." if eco.sell_price(item, self.market[item]) < eco.SELL[item] else ""
        return True, f"You sold {n} {item}{'s' if n > 1 and not item.endswith('h') else ''} for {got} coins. You have {v.coins} coins." + glut

    def _buy(self, v, item):
        if v.place != "market":
            return False, "Things are bought at the market."
        item = str(item).strip().lower()
        if item in eco.SELL:                      # something another villager sold to the stall
            price = eco.stock_price(item)
            if not self.market.get(item):
                return False, f"The stall has no {item} just now. It only has what villagers have sold to it." + self.stocked()
            if v.coins < price:
                return False, f"A {item} costs {price} coins. You have {v.coins}."
            self.market[item] -= 1
            v.coins -= price
            v.take(item)
            return True, f"You bought a {item} for {price} coins. You have {v.coins} coins left."
        if item not in eco.GOODS:
            return False, f"The market sells: {eco.catalogue()}."
        price, kind, what = eco.GOODS[item]
        if v.coins < price:
            v.short = price                       # no use standing at the stall: buying is on offer again once it has the coins
            return False, (f"A {item} costs {price} coins. You have {v.coins}. Coins are earned elsewhere: gather in the garden, orchard, pond or forest and "
                           "sell it here, work in the garden, orchard, kitchen, workshop or library, or make a work of art.")
        if kind in ("tool", "furniture") and (v.has(item) or item in v.furniture):
            return False, f"You already have a {item}."
        v.coins -= price
        v.short = 0
        v.take(item)
        wanted = item in v.wants
        if wanted:
            v.wants.remove(item)
            v.needs["fun"] = min(100.0, v.needs["fun"] + eco.WANT_FUN)
        return True, f"You bought a {item} for {price} coins ({what}). You have {v.coins} coins left." + (" You had wanted one." if wanted else "")

    def stocked(self):
        have = [f"{n} {k} ({eco.stock_price(k)} coins each)" for k, n in sorted(self.market.items()) if n]
        return (" In stock from the villagers: " + ", ".join(have) + ".") if have else ""

    def _has(self, x, what, n):
        return x.coins >= n if what == "coins" else (n == 0 or x.has(what))

    def _move(self, a, b, what, n):
        if what == "coins":
            a.coins -= n
            b.coins += n
        elif n:
            a.drop(what)
            b.take(what)

    def _trade(self, v, to, give, want):
        o = self.find(v, to)
        if o is None:
            return False, f"{to} is not here." + self._whom(v)
        if o.asleep:
            return False, f"{o.name} is asleep."
        (g, gn), (w, wn) = eco.amount(give), eco.amount(want)
        if not gn and not wn:
            return False, "A trade needs something to give or something wanted."
        if not self._has(v, g, gn):
            return False, f"You do not have {give}. You carry: {v.carrying()}."
        say = lambda what, n: "nothing" if not n else f"{n} coin{'' if n == 1 else 's'}" if what == "coins" else f"a {what}"   # noqa: E731
        self.offers[o.name] = {"from": v.name, "give": (g, gn), "want": (w, wn), "text": f"{say(g, gn)} for {say(w, wn)}"}
        return True, f"You offered {o.name} {say(g, gn)} for {say(w, wn)}."

    def _accept(self, v):
        asked = self.invites.pop(v.name, None) if v.name not in self.offers else None
        if asked:
            o = self.villagers.get(asked["from"])
            if o is None or o.place != v.place:
                return False, "Whoever asked you has gone."
            did = self.outing(o, v, asked["place"], asked["kind"])
            self.last_outing = {**asked, "did": did}
            return True, f"You went to the {asked['place']} with {o.name}{' on a date' if asked['kind'] == 'date' else ''}, and you {did} together."
        offer = self.offers.pop(v.name, None)
        o = self.villagers.get(offer["from"]) if offer else None
        if o is None or o.place != v.place:
            return False, "Nobody has just offered you a trade."
        (g, gn), (w, wn) = offer["give"], offer["want"]
        if not self._has(v, w, wn):
            return False, f"You do not have what {o.name} asked for. You carry: {v.carrying()}."
        if not self._has(o, g, gn):
            return False, f"{o.name} no longer has it."
        self._move(o, v, g, gn)
        self._move(v, o, w, wn)
        return True, f"You accepted: {o.name} gave you {offer['text'].split(' for ')[0]} and you gave {offer['text'].split(' for ')[1]}."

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

        def gain(need, by):
            v.needs[need] = min(100.0, v.needs[need] + by)
            v.last[need] = self.minute
        at_own = v.place == "home" and self.host(v) == v.slot
        if name in v.furniture and name not in OBJECTS:
            if not at_own:
                return False, f"Your {name} is at home."
            if name == "armchair":
                gain("energy", 12)
                return True, f"You sat in your armchair. Energy is now {v.needs['energy']:.0f}."
            gain("fun", 14 if name == "fish tank" else 8)
            return True, f"You {'watched the fish in your fish tank' if name == 'fish tank' else 'spent a while with your ' + name}. Fun is now {v.needs['fun']:.0f}."
        if name in eco.GOODS and name not in OBJECTS:
            if not v.has(name):
                return False, f"You do not have a {name}. The market sells one for {eco.GOODS[name][0]} coins."
            kind, others = eco.GOODS[name][1], self.here(v, awake_only=True)
            if kind == "furniture":
                went = ""
                if not at_own:                # carrying it home is part of putting it there
                    v.place, v.home_of, v.knocking, v.arrived = "home", -1, "", self.minute
                    self.place_on_tile(v)
                    went = "You carried it home. "
                v.drop(name)
                v.furniture.append(name)
                gain("fun", 15)
                return True, went + f"You put the {name} in your home. In your home now: {', '.join(v.furniture)}."
            if name == "flute":
                gain("fun", 24)
                for o in others:
                    o.needs["fun"] = min(100.0, o.needs["fun"] + 10)
                return True, f"You played your flute{' for ' + ', '.join(o.name for o in others) if others else ''}. Fun is now {v.needs['fun']:.0f}."
            if name == "kite":
                if v.place in ("home", "kitchen", "library", "workshop", "doorstep"):
                    return False, "A kite is flown outdoors."
                gain("fun", 30)
                return True, f"You flew your kite. Fun is now {v.needs['fun']:.0f}."
            if name == "book":
                gain("fun", 22)
                return True, f"You read your book. Fun is now {v.needs['fun']:.0f}."
            if name == "soap":
                if not at_own:
                    return False, "Soap is for washing at home."
                v.drop(name)
                gain("hygiene", 100)
                return True, "You washed at home with soap. Hygiene is now 100."
            if name == "tea":
                v.drop(name)
                gain("energy", 15)
                return True, f"You drank the tea. Energy is now {v.needs['energy']:.0f}."
            if name == "seeds":
                if v.place != "garden":
                    return False, "Seeds are sown in the garden."
                v.drop(name)
                self.garden = min(12, self.garden + 3)
                return True, "You sowed the seeds. More vegetables are coming up."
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
