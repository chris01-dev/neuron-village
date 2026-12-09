"""Money in the village: what the market pays for, what it sells, what work pays, and what the things are for.

Coins are earned by selling what was gathered, cooked or carved, by working, and for works of art (the better the
work came out, the more). They are spent at the market on tools for a pastime, things to use, gifts and furniture
for one's home. Everything here is a fact of the world: prices and effects, the same for everyone.
"""
START_COINS = 8
WAGE, WORK_ENERGY = 3, 9                          # one turn of work: coins earned, energy spent
WORKPLACES = {"garden": "weeded the garden", "kitchen": "scrubbed the kitchen", "workshop": "sorted the workshop",
              "library": "shelved books in the library", "orchard": "pruned the orchard"}      # not the market: with work there, nobody left it
JOBS = {"garden": "gardener", "kitchen": "cook", "workshop": "carpenter", "library": "librarian", "orchard": "orchard keeper"}
SKILL_EVERY, SKILL_MOST = 4, 3                    # a coin more a turn for every four turns worked at a place, up to three more
MONEY_TOOLS = ("work", "sell", "buy", "trade", "accept")


def wage(times):
    """What a turn of work pays someone who has worked at that place `times` times before."""
    return WAGE + min(SKILL_MOST, times // SKILL_EVERY)


def sell_price(item, stock):
    """What the stall pays for one of an item it already holds `stock` of: less the more it has, never under half."""
    return max(1, round(SELL[item] * max(0.5, 1 - 0.08 * stock)))


def stock_price(item):
    """What the stall asks for something a villager sold to it."""
    return -(-SELL[item] * 3 // 2)


ART_PAY = {"rough": 0, "plain": 2, "fine": 4, "splendid": 7, "masterwork": 12}

# what the market pays for one of each
SELL = {"vegetable": 2, "fish": 3, "apple": 2, "berry": 1, "mushroom": 2, "wood": 2, "flower": 1, "meal": 5, "stew": 8, "pie": 7,
        "toy": 6, "note": 1}
# what the market sells: name -> (price, kind, what it is for)
GOODS = {
    "fishing rod": (12, "tool", "with it, fishing at the pond always catches two fish"),
    "basket": (8, "tool", "with it, you gather twice as much in the garden, the orchard and the forest"),
    "paints": (10, "tool", "with them, a painting can be made anywhere and is more fun to make"),
    "flute": (14, "pastime", "use it anywhere to play music"),
    "kite": (8, "pastime", "use it outdoors to fly it"),
    "book": (6, "pastime", "use it anywhere to read"),
    "soap": (3, "once", "use it at home to wash"),
    "tea": (3, "once", "use it to rest a little"),
    "seeds": (2, "once", "use them in the garden and more vegetables grow"),
    "honey cake": (6, "food", "food; also a gift"),
    "ribbon": (3, "gift", "a gift"),
    "bouquet": (4, "gift", "a gift"),
    "music box": (14, "gift", "a gift"),
    "rug": (10, "furniture", "furniture for your home"),
    "plant": (6, "furniture", "furniture for your home"),
    "lamp": (8, "furniture", "furniture for your home"),
    "picture": (9, "furniture", "furniture for your home"),
    "table": (12, "furniture", "furniture for your home"),
    "armchair": (14, "furniture", "furniture for your home; use it at home to rest"),
    "shelf": (12, "furniture", "furniture for your home"),
    "fish tank": (16, "furniture", "furniture for your home; use it at home to watch the fish"),
}
FURNITURE = [g for g, (_, kind, _) in GOODS.items() if kind == "furniture"]
GIFTS = [g for g, (_, kind, _) in GOODS.items() if kind == "gift"] + ["honey cake"]
USABLE = [g for g, (_, kind, _) in GOODS.items() if kind in ("pastime", "once", "furniture")]
COMFORT_FUN = 4                                   # fun on waking, for each piece of furniture at home (at most five count)
WANT_FUN = 25                                     # fun from getting something one wanted
GIFT_FUN = 18                                     # fun from being given a gift
MAX_WANTS = 2


def catalogue():
    return ", ".join(f"{g} {p}" for g, (p, _, _) in GOODS.items())


def amount(text):
    """What a villager named in a trade or a gift: ("coins", n) for "5 coins", else (the item, 1). ("", 0) for nothing."""
    t = " ".join(str(text).lower().split()).strip(". ")
    if t in ("", "nothing", "none"):
        return "", 0
    parts = t.split()
    if parts[-1] in ("coin", "coins"):
        try:
            return "coins", max(0, int(parts[0])) if len(parts) > 1 else 1
        except ValueError:
            return "coins", 1
    for lead in ("a ", "an ", "the ", "one ", "1 ", "my "):
        if t.startswith(lead):
            t = t[len(lead):]
    return t, 1
