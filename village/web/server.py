"""The village in a browser: a FastAPI app around a Runtime.

The simulation runs in one background thread (a turn at a time, with pause, step and speed); the browser polls
/api/poll for the world's state and the events since its last poll. Everything shown is read from what the village
already keeps: nothing here feeds back into a villager's prompt.

    uv run python -m village                 # the saved village "main", or a fresh one: http://127.0.0.1:8000
    uv run python -m village --fresh         # start over
    uv run python -m village --headless 48   # no browser: run 48 game hours and save
"""
import json
import os
import threading
import time
from collections import deque

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..genetics import chromosome as ch
from ..models.registry import SPECIES
from ..steering.bias import Bias
from ..world import card
from ..world import layout, lessons
from ..world.tools import TOOLS
from .looks import look

STATIC = os.path.join(os.path.dirname(__file__), "static")
SPEEDS = {"slow": 2.5, "normal": 0.6, "fast": 0.0, "faster": 0.0, "fastest": 0.0}     # seconds the simulation rests after a turn
# "fast" already rests no time at all: what a turn takes is the models. Beyond it the village's clock runs faster instead:
# more game minutes pass in a round of turns, so needs fall, days end and children come sooner in real time.
CLOCK = {"faster": 2, "fastest": 3}


def lean(e):
    """An event as the browser gets it: no prompts, no token ids (the debug view asks for those by id)."""
    out = {k: v for k, v in e.items() if not k.startswith("_") and k not in ("tries", "asked", "child_replies", "rounds")}
    if e["kind"] == "turn":
        out["retries"] = len(e["tries"]) - 1
    return out


class Sim:
    """The simulation thread and what the browser may ask of it."""

    def __init__(self, rt):
        self.rt, self.v = rt, rt.village
        self.events, self.next_id = deque(maxlen=3000), 1
        self.turns = {}                       # event id -> the turn's exact prompts and raw outputs (the last 400)
        self.verdicts = {}                    # event id -> what the orchestrator was asked and answered
        self.paused, self.speed, self.steps_due, self.stop = True, "normal", 0, False
        self.round_minutes = min(10, self.v.world.minutes_per_turn)     # a round of turns at the ordinary clock
        self.v.world.minutes_per_turn = self.round_minutes
        self.busy = ""                        # what the simulation is doing right now (shown in the top bar)
        self.lock = threading.Lock()
        self.error = None
        self._tokens = {}                     # (species, site, neuron) -> what it raises and lowers
        for mind in self.v.minds.values():
            mind.trace = True
        self.v.listeners.append(self.on_event)
        self.thread = threading.Thread(target=self.loop, daemon=True)

    # ---------- the thread ----------
    def loop(self):
        while not self.stop:
            if self.paused and self.steps_due <= 0:
                time.sleep(0.05)
                continue
            try:
                self.v.step()
                for fn in list(self.v.between):
                    fn()
                if self.steps_due > 0:
                    self.steps_due -= 1
                if self.v.turns % 30 == 0:
                    self.rt.save()
                try:                                 # hand unused GPU memory back after every turn: six models and the reader share one card
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
            except Exception as e:   # noqa: BLE001  (a thread boundary: the error goes to the page, the village pauses)
                import traceback
                self.error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
                self.paused = True
            time.sleep(SPEEDS.get(self.speed, 0.6))

    def on_event(self, e):
        with self.lock:
            eid = self.next_id
            self.next_id += 1
            if e["kind"] == "turn":
                mind = self.v.minds.get(e["name"])
                tries = []
                for t in e["tries"]:
                    shown = mind.lm.render(t["messages"], TOOLS) if hasattr(mind, "lm") else json.dumps(t["messages"], indent=1)
                    tries.append({"prompt": shown, "raw": t["raw"], "error": t.get("error")})
                self.turns[eid] = {"name": e["name"], "time": self.v.world.time_text(), "tries": tries, "tool": e["tool"],
                                   "args": e["args"], "result": e["result"]}
                for old in [k for k in self.turns if k < eid - 400]:
                    del self.turns[old]
            elif e["kind"] == "experience":
                self.verdicts[eid] = {"asked": e.get("asked"), "verdicts": e["verdicts"], "changes": e["changes"],
                                      "transcript": e.get("transcript")}
                for old in [k for k in self.verdicts if k < eid - 400]:
                    del self.verdicts[old]
            self.events.append({"id": eid, **lean(e)})

    # ---------- what the browser sees ----------
    def snapshot(self):
        w, g, ex = self.v.world, self.rt.genetics, self.rt.experience
        people = []
        for name, x in list(w.villagers.items()):
            if x.retired:
                continue
            mind = self.v.minds.get(name)
            table = g.tables.get(name) if g else None
            people.append({
                "name": name, "species": x.species, "label": SPECIES[x.species].label if x.species in SPECIES else x.species,
                "place": x.place, "x": x.x, "y": x.y, "asleep": x.asleep, "slot": x.slot,
                "needs": {k: round(val) for k, val in x.needs.items()}, "carries": dict(x.carries), "parents": list(x.parents),
                "coins": x.coins, "furniture": list(x.furniture), "wants": list(x.wants), "bedtime": x.bedtime,
                "born": x.born, "fitness": g.fitness.get(name) if g else None, "look": look(x.species, table),
                "neurons": len(mind.bias) if hasattr(mind, "bias") else 0,
                "feeling": ({k: m[k] for k in ("feeling", "minute", "with")} if (m := ((ex.marks.get(name) or [None])[-1] if ex else None)) else None),
                "readout": (ex.readouts.get(name) or [None])[-1] if ex else None})
        return {"time": w.time_text(), "minute": w.minute, "day": w.day, "clock": w.clock, "night": w.is_night(),
                "paused": self.paused, "speed": self.speed, "turns": self.v.turns, "error": self.error, "status": self.v.status,
                "market": {k: n for k, n in w.market.items() if n},
                "artworks": [{k: a.get(k) for k in ("id", "form", "place", "title", "by", "quality")} for a in w.artworks[-40:]],
                "garden": w.garden, "pond": w.pond, "stock": dict(w.stock), "fire": w.fire_until > w.minute, "villagers": people,
                "pregnancy": ({k: v for k, v in g.pregnancy.items()} if g and g.pregnancy else None),
                "births": len(g.births) if g else 0, "failed": len(g.failed) if g else 0}

    def villager(self, name):
        w, mem, g, ex = self.v.world, self.v.memory, self.rt.genetics, self.rt.experience
        if name not in w.villagers:
            raise HTTPException(404, "no such villager")
        x, mind = w.villagers[name], self.v.minds.get(name)
        log = Bias.read_log(os.path.join(self.rt.folder, "bias_" + name))[-200:] if hasattr(mind, "bias") else []
        log += list(getattr(getattr(mind, "bias", None), "_pending", []))
        changes = [{"at": c.get("at"), "cause": c.get("cause"), "neurons": len(c.get("changed", [])), "size": c.get("size"),
                    "top": sorted(c.get("changed", []), key=lambda r: -abs(r[3] - r[2]))[:6]} for c in log[-60:]]
        sources = {}          # where the pushed neurons came from, by kind of cause: steps taken and dose moved
        for c in (Bias.read_log(os.path.join(self.rt.folder, "bias_" + name)) if hasattr(mind, "bias") else []) + list(getattr(getattr(mind, "bias", None), "_pending", [])):
            k = (c.get("cause") or {}).get("kind") or "other"
            s = sources.setdefault(k, {"steps": 0, "moved": 0.0})
            s["steps"] += 1
            s["moved"] = round(s["moved"] + sum(abs(r[3] - r[2]) for r in c.get("changed", [])), 4)
        seed = os.path.join("data", "founders", name)       # a founder's seeding is logged with the founder, not with the run
        if not x.parents and not {"founder", "nature"} & set(sources) and os.path.exists(seed + ".json") and hasattr(mind, "bias"):
            sources["founder"] = {"steps": 1, "moved": round(sum(abs(d) for d in Bias.load(seed).doses.values()), 4)}
        rel = mem.relationships(name)
        for o, r in rel.items():
            back = mem.relationship(o, name)
            r.update(bond=card.bond(r), back=back["affinity"] if back else None,
                     shared=[{"minute": m, "text": t} for m, t in mem.shared(name, o, 3)])
        drift = list((ex.drift.get(name) if ex else None) or []) + [0.0] * len(lessons.AXES)
        return {
            "name": name, "species": x.species, "born": x.born, "parents": list(x.parents), "retired": x.retired,
            "needs": {k: round(v) for k, v in x.needs.items()}, "since": {k: round(w.since(x, k), 1) for k in x.needs},
            "carries": dict(x.carries), "place": x.place, "bedtime": x.bedtime, "skills": dict(x.skills), "money_share": round(x.money_turns / x.turns, 3) if x.turns else None, "coins": x.coins, "furniture": list(x.furniture), "wants": list(x.wants),
            "table": g.tables.get(name) if g else None, "consensus": self.consensus_table(), "themes": list(ch.NAMES),
            "fitness": g.fitness.get(name) if g else None, "fitness_parts": g.parts.get(name) if g else None,
            "readouts": (ex.readouts.get(name) or [])[-12:] if ex else [],
            "relationships": rel, "sources": sources,
            "marks": (ex.marks.get(name) or [])[-40:][::-1] if ex else [],
            "drift": [{"lo": lo, "hi": hi, "value": d} for (lo, hi), d in zip(lessons.AXES, drift)],
            "step": ex.step if ex else None,
            "push": round(sum(mind.lm.push_size(mind.bias.doses)), 3) if hasattr(getattr(mind, "lm", None), "push_size") else None,
            "recent": [{"minute": m, "text": t} for m, t in mem.recent(name, 14)],
            "memories": [{"minute": m, "text": t} for m, t in mem.retrieve(name, w.minute, n=8, skip_recent=14)],
            "changes": changes[::-1],
            "card": card.messages(w, mem, x) if not x.retired else None,
        }

    def consensus_table(self):
        g = self.rt.genetics
        if not g or g.consensus is None or not g.chromosomes:
            return None
        name = next(iter(g.chromosomes))
        return ch.gene_means(g.consensus, g.gene_index(name)).round(5).tolist()

    def neurons(self, name):
        """The neuron viewer's data: the model's shape, every pushed neuron with its dose, and the last turn token by
        token (the neurons furthest from their usual activation at each generated token)."""
        mind = self.v.minds.get(name)
        if mind is None or not hasattr(mind, "lm"):
            raise HTTPException(404, "no model behind this villager")
        lm, last = mind.lm, mind.last or {}
        frames = []
        for idx, off in last.get("frames") or []:
            frames.append([[s, int(n), round(float(v), 3)] for s in range(idx.shape[0]) for n, v in zip(idx[s].tolist(), off[s].tolist())])
        ids = last.get("ids") or []
        return {"name": name, "species": lm.key, "sites": lm.S, "inter": lm.inter, "hidden": lm.hidden,
                "bias": [[s, n, round(d, 5)] for (s, n), d in sorted(mind.bias.doses.items())],
                "tokens": [lm.tok.decode([t]) for t in ids][:len(frames)], "frames": frames,
                "raw": last.get("raw", "")}

    def neuron(self, name, site, n):
        """One neuron, for the viewer's hover: its dose and where that came from, what its write direction raises
        and lowers when read straight off the output matrix, and where in the last turn it fired unusually."""
        mind = self.v.minds.get(name)
        if mind is None or not hasattr(mind, "lm") or not (0 <= site < mind.lm.S and 0 <= n < mind.lm.inter):
            raise HTTPException(404, "no such neuron")
        key = (mind.lm.key, site, n)
        if key not in self._tokens:
            up, down = mind.lm.neuron_tokens(site, n) if hasattr(mind.lm, "neuron_tokens") else ([], [])
            self._tokens[key] = (up, down)
            if len(self._tokens) > 4000:
                self._tokens.pop(next(iter(self._tokens)))
        up, down = self._tokens[key]
        log = Bias.read_log(os.path.join(self.rt.folder, "bias_" + name)) if hasattr(mind, "bias") else []
        log += list(getattr(mind.bias, "_pending", []))
        causes = []
        for c in log:
            for s, m, a, b in c.get("changed", []):
                if s == site and m == n:
                    k = c.get("cause") or {}
                    causes.append({"kind": k.get("kind"), "with": k.get("with"), "origin": k.get("origin"), "day": k.get("day"),
                                   "valence": k.get("valence"), "by": round(b - a, 4)})
        last, fired = mind.last or {}, []
        toks = last.get("ids") or []
        for t, (idx, off) in enumerate(last.get("frames") or []):
            hit = (idx[site] == n).nonzero()
            if len(hit) and t < len(toks):
                fired.append([mind.lm.tok.decode([toks[t]]), round(float(off[site][int(hit[0])]), 2)])
        return {"site": site, "n": n, "dose": mind.bias.doses.get((site, n), 0.0), "raises": up, "lowers": down,
                "causes": causes[-6:], "fired": fired[:12]}

    def society(self):
        """Everything the villagers have made, and what each holds toward each."""
        w, mem = self.v.world, self.v.memory
        names = [n for n, x in w.villagers.items() if not x.retired]
        rel = {a: {b: {"affinity": round(r["affinity"], 2), "bond": card.bond(r)} for b, r in mem.relationships(a).items() if b in names} for a in names}
        return {"artworks": w.artworks[::-1], "names": names, "relations": rel}

    def lineage(self):
        g = self.rt.genetics
        if not g:
            return {"lineage": {}, "births": [], "failed": [], "history": []}
        slim = lambda r: {k: v for k, v in r.items() if k not in ("rounds", "child_replies")}
        return {"lineage": g.lineage, "births": [slim(b) for b in g.births], "failed": [slim(b) for b in g.failed],
                "history": g.history[-30:], "consensus": self.consensus_table(), "themes": list(ch.NAMES),
                "woc": g.cfg["woc"]}


def create_app(rt):
    sim = Sim(rt)
    app = FastAPI(title="Neuron Village")
    app.state.sim = sim

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC, "index.html"))

    @app.get("/api/map")
    def world_map():
        return layout.as_json()

    @app.get("/api/poll")
    def poll(after: int = 0):
        with sim.lock:
            events = [e for e in sim.events if e["id"] > after]
        return JSONResponse({"state": sim.snapshot(), "events": events[-200:], "busy": sim.busy})

    @app.post("/api/control/{action}")
    def control(action: str, value: str = ""):
        if action == "pause":
            sim.paused = True
        elif action == "play":
            sim.paused, sim.error = False, None
        elif action == "step":
            sim.steps_due += 1
        elif action == "speed" and value in SPEEDS:
            sim.speed = value
            sim.v.world.minutes_per_turn = sim.round_minutes * CLOCK.get(value, 1)
        elif action == "save":
            with rt.gate:
                rt.save()
        elif action == "load":
            was, sim.paused = sim.paused, True
            with rt.gate:
                rt.reload()
            sim.paused = was
        else:
            raise HTTPException(400, "unknown action")
        return {"ok": True, "paused": sim.paused, "speed": sim.speed}

    @app.get("/api/villager/{name}")
    def villager(name: str):
        return sim.villager(name)

    @app.get("/api/neurons/{name}")
    def neurons(name: str):
        return sim.neurons(name)

    @app.get("/api/neuron/{name}/{site}/{n}")
    def neuron(name: str, site: int, n: int):
        return sim.neuron(name, site, n)

    @app.get("/api/society")
    def society():
        return sim.society()

    @app.get("/api/lineage")
    def lineage():
        return sim.lineage()

    @app.get("/api/turn/{eid}")
    def turn(eid: int):
        if eid not in sim.turns:
            raise HTTPException(404, "that turn is no longer kept")
        return sim.turns[eid]

    @app.get("/api/verdict/{eid}")
    def verdict(eid: int):
        if eid not in sim.verdicts:
            raise HTTPException(404, "that verdict is no longer kept")
        return sim.verdicts[eid]

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    sim.thread.start()
    return app
