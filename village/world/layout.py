"""The village's ground plan: where every place is, what is solid, where the doors are, and the paths between them.

48 x 32 tiles of 16 px. Buildings (the six homes, the kitchen, the library, the workshop) are rooms with walls and
one door; the other places are open ground. Everything here is computed once and is the same on every start: the
front end draws from it and finds its way on it (a villager never walks through a wall, a tree or the water), and
the world places villagers only on tiles that can be reached.

    SOLID      set of (x, y) nobody can stand on or cross
    STANDING   place -> the tiles a villager at that place may stand on (homes: one list per home)
    PATHS      tiles of the dirt paths from every place to the plaza
    OBJECTS    the things a villager can use: name -> {place, tile, what the page draws}
"""
import random
from collections import deque

W, H, TILE = 48, 32, 16

# x, y, w, h. Buildings include their walls.
BUILDINGS = {"kitchen": (22, 2, 8, 6), "library": (32, 2, 7, 6), "workshop": (41, 3, 6, 6)}
HOMES = [(2, 2, 5, 5), (8, 2, 5, 5), (14, 2, 5, 5), (2, 25, 5, 5), (8, 25, 5, 5), (14, 25, 5, 5)]
OPEN = {"garden": (2, 10, 9, 6), "orchard": (2, 18, 9, 5), "campfire": (13, 17, 4, 4), "plaza": (18, 12, 12, 8),
        "well": (23, 15, 2, 2), "playground": (33, 11, 8, 6), "meadow": (33, 19, 8, 5), "pond": (20, 23, 10, 7),
        "forest": (36, 25, 11, 6), "market": (12, 10, 5, 5)}
STALL = [(13, 10), (14, 10), (15, 10)]          # the market's stall: three tiles along the top of the market
AREAS = {**BUILDINGS, **OPEN}
PLACES = ["home", "kitchen", "library", "workshop", "garden", "orchard", "forest", "meadow", "well", "plaza", "playground",
          "pond", "campfire", "market"]

# What can be used, and where it stands (the tile is solid unless the object is walked onto, like the hammock).
OBJECTS = {
    "bench": {"place": "plaza", "tile": (19, 18), "solid": True},
    "notice board": {"place": "plaza", "tile": (28, 12), "solid": True},
    "lute": {"place": "plaza", "tile": (28, 18), "solid": True},
    "swing": {"place": "playground", "tile": (35, 12), "solid": True},
    "ball": {"place": "playground", "tile": (39, 15), "solid": False},
    "bookshelf": {"place": "library", "tile": (33, 3), "solid": True},
    "desk": {"place": "library", "tile": (37, 3), "solid": True},
    "workbench": {"place": "workshop", "tile": (42, 4), "solid": True},
    "fire": {"place": "campfire", "tile": (14, 18), "solid": True},
    "hammock": {"place": "meadow", "tile": (39, 20), "solid": False},
    "stove": {"place": "kitchen", "tile": (23, 3), "solid": True},
}


def door(rect):
    x, y, w, h = rect
    return (x + w // 2, y + h - 1)


def _walls(rect):
    x, y, w, h = rect
    ring = {(i, j) for i in range(x, x + w) for j in range(y, y + h) if i in (x, x + w - 1) or j in (y, y + h - 1)}
    ring.discard(door(rect))
    return ring


def _inside(rect):
    x, y, w, h = rect
    return [(i, j) for j in range(y + 1, y + h - 1) for i in range(x + 1, x + w - 1)]


def _in(rect, t, pad=0):
    x, y, w, h = rect
    return x - pad <= t[0] < x + w + pad and y - pad <= t[1] < y + h + pad


def _water():
    x, y, w, h = OPEN["pond"]
    cx, cy = x + w / 2, y + h / 2
    return {(i, j) for i in range(x, x + w) for j in range(y, y + h)
            if ((i + 0.5 - cx) / (w / 2 - 0.6)) ** 2 + ((j + 0.5 - cy) / (h / 2 - 0.6)) ** 2 <= 1.0}


def _bfs(start, goal, solid):
    """The shortest walk between two tiles (4 directions), or [] when there is none."""
    prev, todo = {start: None}, deque([start])
    while todo:
        t = todo.popleft()
        if t == goal:
            out = []
            while t is not None:
                out.append(t)
                t = prev[t]
            return out[::-1]
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (t[0] + d[0], t[1] + d[1])
            if 0 <= n[0] < W and 0 <= n[1] < H and n not in solid and n not in prev:
                prev[n] = t
                todo.append(n)
    return []


def _build():
    rng = random.Random(11)
    walls = set()
    for r in list(BUILDINGS.values()) + HOMES:
        walls |= _walls(r)
    water = _water()
    solid = walls | water | {(i, j) for i in range(23, 25) for j in range(15, 17)}          # the well itself
    solid |= {o["tile"] for o in OBJECTS.values() if o["solid"]} | set(STALL)
    # furniture that is not used through `use`: a bed in every home (top left corner of the room)
    beds = [(x + 1, y + 1) for x, y, _, _ in HOMES]
    # trees: rows in the orchard, a thicket in the forest (both leave room to walk), and scattered ones on open grass
    orchard = {(i, j) for i in range(3, 11, 2) for j in (18, 20, 22)}
    fx, fy, fw, fh = OPEN["forest"]
    forest = {(i, j) for i in range(fx, fx + fw) for j in range(fy, fy + fh) if (i * 7 + j * 13) % 5 == 0 and (i + j) % 2 == 0}
    solid |= orchard | forest
    # paths: from every door and every open place to the middle of the plaza
    hub = (24, 18)
    ends = [door(r) for r in list(BUILDINGS.values()) + HOMES]
    ends = [(x, y + 1) for x, y in ends]                      # the tile in front of the door
    ends += [(11, 13), (11, 20), (15, 21), (33, 14), (33, 21), (24, 22), (36, 27), (25, 17), (16, 13)]
    paths = set()
    for e in ends:
        paths |= set(_bfs(e, hub, solid))
    taken = set(paths)
    for r in list(AREAS.values()) + HOMES:
        x, y, w, h = r
        taken |= {(i, j) for i in range(x - 1, x + w + 1) for j in range(y - 1, y + h + 1)}
    trees = set()
    while len(trees) < 70:
        t = (rng.randrange(W), rng.randrange(H))
        if t not in taken and t not in solid and not any(abs(t[0] - o[0]) + abs(t[1] - o[1]) < 2 for o in trees):
            trees.add(t)
    solid |= trees
    # where a villager at a place may stand
    standing = {}
    for name, r in BUILDINGS.items():
        standing[name] = [t for t in _inside(r) if t not in solid]
    for name, r in OPEN.items():
        x, y, w, h = r
        if name == "pond":        # the shore around the water
            tiles = [(i, j) for i in range(x - 1, x + w + 1) for j in range(y - 1, y + h + 1)]
            tiles = [t for t in tiles if t not in water and any((t[0] + a, t[1] + b) in water for a in (-1, 0, 1) for b in (-1, 0, 1))]
        elif name == "well":
            tiles = [(22, 15), (22, 16), (25, 15), (25, 16), (23, 17), (24, 17), (23, 14), (24, 14)]
        else:
            tiles = [(i, j) for i in range(x, x + w) for j in range(y, y + h)]
        standing[name] = [t for t in tiles if t not in solid and 0 <= t[0] < W and 0 <= t[1] < H]
    wx, wy, ww, wh = OPEN["well"]
    standing["plaza"] = [t for t in standing["plaza"] if not _in(OPEN["well"], t, 1)]
    homes = [[t for t in _inside(r) if t not in solid] for r in HOMES]
    return {"solid": solid, "walls": walls, "water": water, "paths": paths, "trees": trees, "orchard": orchard, "forest": forest,
            "standing": standing, "homes": homes, "beds": beds}


_B = _build()
SOLID, WALLS, WATER, PATHS, TREES, STANDING, HOME_TILES, BEDS = (_B[k] for k in ("solid", "walls", "water", "paths", "trees", "standing", "homes", "beds"))
ORCHARD_TREES, FOREST_TREES = _B["orchard"], _B["forest"]


def route(a, b):
    """The walk between two tiles around everything solid (the destination itself may be a solid tile's neighbour)."""
    return _bfs(tuple(a), tuple(b), SOLID - {tuple(a), tuple(b)})


def as_json():
    """Everything the page needs to draw the village and find its way in it."""
    rows = ["".join("#" if (x, y) in SOLID else "." for x in range(W)) for y in range(H)]
    return {"w": W, "h": H, "tile": TILE, "areas": AREAS, "buildings": BUILDINGS, "open": OPEN, "homes": HOMES,
            "doors": {**{k: door(r) for k, r in BUILDINGS.items()}, "homes": [door(r) for r in HOMES]},
            "solid": rows, "walls": sorted(WALLS), "water": sorted(WATER), "paths": sorted(PATHS), "trees": sorted(TREES),
            "orchard": sorted(ORCHARD_TREES), "forest": sorted(FOREST_TREES), "beds": BEDS,
            "stall": STALL,
            "objects": {k: {"place": o["place"], "tile": o["tile"]} for k, o in OBJECTS.items()}}
