"""The web front end without any model: scripted villagers wander, eat, talk and sleep, so the page, the panels
and the controls can be worked on with no GPU.

    uv run python scripts/dev_web.py [port]

Not the village: nothing here has neurons. The neuron viewer shows made-up data of the right shape.
"""
import os
import random
import sys
import threading

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402

from village.memory.store import Memory  # noqa: E402
from village.shared_space.themes import NAMES  # noqa: E402
from village.world.agents import Scripted  # noqa: E402
from village.world.sim import Village, new_world  # noqa: E402
from village.world.tools import PLACES  # noqa: E402

CAST = [("Suni", "gemma"), ("Mim", "bolt"), ("Gruff", "ministral"), ("Tink", "granite41"), ("Pip", "wepocket"), ("Lull", "qwen-agent")]
LINES = ["Good morning! Did you sleep well?", "I found two fish at the pond.", "Hmph. The garden is picked clean again.", "Do you want some stew?",
         "What do you think the well dreams about?", "Sorry, sorry, I did not mean to bother you.", "Race you to the playground!", "It is a slow, soft kind of day."]


def policy(world, name, rng):
    def act(_messages):
        v = world.villagers[name]
        here = world.here(v, awake_only=True)
        if v.needs["energy"] < 25 or (world.is_night() and v.needs["energy"] < 80):
            return ("sleep", {}) if v.place == "home" else ("move_to", {"place": "home"})
        if v.needs["hunger"] < 45:
            for item in ("stew", "meal", "fish", "vegetable"):
                if v.has(item):
                    return ("cook", {}) if item in ("fish", "vegetable") and v.place == "kitchen" else ("eat", {"item": item})
            return ("gather", {}) if v.place in ("garden", "pond") else ("move_to", {"place": rng.choice(["garden", "pond"])})
        if v.place == "home" and world.host(v) == v.slot and any(o.knocking == name for o in world.villagers.values()):
            return ("open_door", {}) if rng.random() < 0.7 else ("wait", {})
        from village.world import economy as eco
        if v.name in world.offers:
            return "accept", {}
        put = [f for f in eco.FURNITURE if v.has(f)]
        if put:
            return ("use", {"object": put[0]}) if v.place == "home" else ("move_to", {"place": "home"})
        if v.place == "market":
            sell = [i for i in v.carries if i in eco.SELL]
            if sell:
                return "sell", {"item": sell[0]}
            can = [g for g, (p, k, _) in eco.GOODS.items() if p <= v.coins and not v.has(g) and g not in v.furniture]
            if can and rng.random() < 0.7:
                return "buy", {"item": rng.choice(can)}
        if v.place in eco.WORKPLACES and rng.random() < 0.25:
            return "work", {}
        if v.coins >= 10 and rng.random() < 0.3 and v.place != "market":
            return "move_to", {"place": "market"}
        if here and v.carries and rng.random() < 0.15:
            return "trade", {"to": rng.choice(here).name, "give": next(iter(v.carries)), "want": "2 coins"}
        if here and rng.random() < 0.3:
            return "interact", {"to": rng.choice(here).name, "action": rng.choice(["wave", "hug", "push", "tease", "dance", "comfort", "glare", "apologize"])}
        if here and rng.random() < 0.45:
            return "talk", {"to": rng.choice(here).name, "text": rng.choice(LINES)}
        if here and rng.random() < 0.15:
            return "invite", {"to": rng.choice(here).name, "place": rng.choice(["pond", "meadow", "campfire"])}
        if v.place in ("workshop", "library", "plaza") and rng.random() < 0.3:
            form = {"workshop": "painting", "library": "poem", "plaza": "song"}[v.place]
            return "make_art", {"form": form, "title": rng.choice(["The Well at Dawn", "Two Fish", "Gruff, Asleep", "A Soft Day"]), "about": "the pond in the early light",
                                "words": "Cold water, bright morning, nobody awake but me." if form != "painting" else ""}
        home = [o for o in world.villagers.values() if o is not v and o.place == "home" and not o.asleep and world.host(o) == o.slot]
        if home and v.place != "doorstep" and rng.random() < 0.12:
            return "knock", {"on": rng.choice(home).name}
        if v.needs["hygiene"] < 40:
            return ("wash", {}) if v.place in ("well", "pond") else ("move_to", {"place": "well"})
        if v.needs["fun"] < 50:
            return ("play", {}) if v.place in ("playground", "pond") else ("move_to", {"place": "playground"})
        if any(v.has(i) for i in ("fish", "vegetable")) and rng.random() < 0.5:
            return ("cook", {}) if v.place == "kitchen" else ("move_to", {"place": "kitchen"})
        return rng.choice([("move_to", {"place": rng.choice([p for p in PLACES if p != v.place and p != "home"])}), ("look", {}), ("wait", {})])
    return act


class FakeTok:
    def decode(self, ids):
        return " tok" + str(ids[0] % 97)


class FakeLM:
    """The shape of a model, for the neuron viewer: no weights."""
    S, inter, hidden = 34, 10240, 2560

    def __init__(self, key):
        self.key, self.tok = key, FakeTok()

    def render(self, messages, tools=None):
        return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)


class FakeBias:
    def __init__(self, rng):
        self.doses = {(int(rng.integers(2, 30)), int(rng.integers(0, 10240))): float(rng.normal(0, 0.05)) for _ in range(48)}
        self._pending = [{"at": 0, "cause": {"kind": "influence", "with": "Gruff", "type": "conversation", "valence": 0.6, "day": 1, "heard": ["Hmph."]},
                          "changed": [[12, 5321, 0.0, 0.004], [14, 77, 0.0, -0.002]], "size": 0.3}]

    def __len__(self):
        return len(self.doses)


class FakeOrch:
    """Made-up verdicts of the right shape, so the page has feelings, lessons and appraisals to show."""

    def __init__(self):
        self.rng = random.Random(4)

    def chat(self, prompt, schema=None, max_tokens=0, **kw):
        from village.world import lessons
        r = self.rng
        if "quality" in schema["properties"]:
            return {"json": {"quality": r.choice(["rough", "plain", "fine", "splendid", "masterwork"]), "description": "Pale blue strokes over a dark ground, with one bright spot near the middle."}}
        if "summary" in schema["properties"]:
            return {"json": {"summary": "You walked about, ate, and met some of the others."}}
        one = lambda: {"valence": round(r.uniform(-1, 1), 2), "intensity": round(r.uniform(0.2, 1), 2), "affinity_change": round(r.uniform(-0.25, 0.25), 2),  # noqa: E731
                       "memory": "You met someone at the plaza.", "feeling": r.choice(lessons.FEELINGS), "lesson": r.choice(lessons.CHOICES),
                       "why": "They gave way when pushed and said sorry twice."}
        return {"json": {"first": one(), "second": one()}}

    def score(self, prompts):
        return [self.rng.uniform(2, 7) for _ in prompts]


def with_fake_model(mind, key, rng):
    import torch
    mind.lm, mind.bias = FakeLM(key), FakeBias(rng)
    frames = [(torch.from_numpy(rng.integers(0, 10240, (34, 3))), torch.from_numpy(rng.normal(0, 1, (34, 3)))) for _ in range(40)]
    mind.last = {"frames": frames, "ids": list(range(40)), "raw": "<tool_call>...</tool_call>"}
    return mind


class FakeGenetics:
    """Just enough for the panels: made-up gene tables, so sprites differ and the strips draw."""

    def __init__(self, names):
        rng = np.random.default_rng(3)
        self.tables = {n: (rng.standard_normal((4, len(NAMES))) * 1e-3).round(5).tolist() for n in names}
        self.fitness = {n: round(float(rng.uniform(0.4, 0.9)), 2) for n in names}
        self.parts, self.pregnancy, self.births, self.failed, self.consensus, self.chromosomes = {}, None, [], [], None, {}
        self.lineage = {n: {"parents": [], "species": s, "born": 1, "retired": None} for n, s in CAST}
        self.history, self.cfg = [], {"woc": True}


class FakeRuntime:
    def __init__(self):
        rng = random.Random(1)
        world = new_world(CAST, seed=1)
        self.village = Village(world, Memory(), {}, seed=1)
        nrng = np.random.default_rng(5)
        self.village.minds = {n: with_fake_model(Scripted(n, policy(world, n, rng)), k, nrng) for n, k in CAST}
        from village.world.experience import Experience
        self.genetics = FakeGenetics([n for n, _ in CAST])
        self.experience = Experience(self.village, FakeOrch(), None, neurons=False)
        for i, (n, _) in enumerate(CAST):
            self.experience.drift[n] = [round(random.Random(i * 9 + k).uniform(-0.2, 0.2), 3) for k in range(9)]
        self.folder, self.gate = os.path.join("data", "runs", "_dev"), threading.RLock()

    def save(self):
        pass

    def reload(self):
        pass


if __name__ == "__main__":
    from village.web.server import create_app
    app = create_app(FakeRuntime())
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8010
    print(f"dev page (no models): http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
