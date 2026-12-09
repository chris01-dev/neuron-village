"""A running village: the models, the world, memory, experience and genetics put together, saved and resumed.

    rt = Runtime("main").start()      # a fresh village from config/village.yaml, or the saved one under data/runs/main
    rt.run(hours=24)                  # headless; the web server drives the same object one step at a time
    rt.save(); rt.close()

Everything a run needs to continue is in its folder: state.json (the world and the scheduler), memory.save.sqlite
(memories and relationships as of the save; memory.sqlite is the working copy), bias_<name>.json with its change
log, experience_<name>.pt (running baselines), genetics.json, archive/ (retired villagers), events.jsonl (everything
that happened).

One lock (rule 3): every villager's model and the orchestrator share `gate`, so one generation runs at a time.
"""
import json
import os
import shutil
import threading
import time

from .genetics.founders import load_config
from .genetics.life import Genetics
from .memory.store import Memory
from .models.lm import LM
from .models.orchestrator import Orchestrator
from .models.registry import SPECIES
from .steering.bias import Bias
from .steering.judge import Judge
from .world.agents import ModelMind
from .world.experience import Experience
from .world.layout import HOME_TILES, STANDING
from .world.sim import Village, new_world
from .world.state import World

RUNS = os.path.join("data", "runs")
FOUNDERS = os.path.join("data", "founders")


class Runtime:
    def __init__(self, name="main", fresh=False, experience=True, neurons=True, genetics=True, woc=None, plain=False,
                 seed=0, config=None, log=print):
        """fresh: start over even if a save exists. neurons=False: verdicts and memories but no neuron changes.
        plain: founders start with no bias at all. woc: overrides the config's Wisdom of Crowds switch."""
        self.name, self.folder = name, os.path.join(RUNS, name)
        self.cfg = config or load_config()
        self.opts = {"experience": experience, "neurons": neurons, "genetics": genetics, "woc": woc, "plain": plain, "seed": seed}
        self.fresh, self.log = fresh, log
        self.gate = threading.RLock()
        self.lms, self.orch, self.judge, self.village, self.experience, self.genetics = {}, None, None, None, None, None

    # ---------- models ----------
    def load(self, key):
        if key not in self.lms:
            t0 = time.time()
            self.lms[key] = LM(key, self.gate).load()
            self.log(f"loaded {key} in {time.time() - t0:.0f} s")
        return self.lms[key]

    def unload(self, lm):
        self.lms.pop(lm.key, None)
        lm.unload()
        self.log(f"unloaded {lm.key}")

    # ---------- start ----------
    def start(self):
        saved = os.path.join(self.folder, "state.json")
        resume = os.path.exists(saved) and not self.fresh
        if not resume and os.path.isdir(self.folder):
            shutil.rmtree(self.folder)
        os.makedirs(self.folder, exist_ok=True)
        self.orch = Orchestrator(self.gate).start()
        self.judge = Judge(self.orch)
        if resume:
            with open(saved, encoding="utf-8") as f:
                state = json.load(f)
            cast = [(v["name"], v["species"]) for v in state["villagers"] if not v.get("retired")]
        else:
            cast = [(f["name"], f["species"]) for f in self.cfg["founders"]]
        minds = {}
        for name, key in cast:
            lm = self.load(key)
            path = os.path.join(self.folder, "bias_" + name)
            if resume and os.path.exists(path + ".json"):
                bias = Bias.load(path)
            elif not self.opts["plain"] and os.path.exists(os.path.join(FOUNDERS, name + ".json")):
                bias = Bias.load(os.path.join(FOUNDERS, name))      # the founder as seeded; the run keeps its own copy
                bias.save(path)
            else:
                bias = Bias(key, meta={"name": name})
                bias.save(path)
            minds[name] = ModelMind(name, lm, bias)
        world = World() if resume else new_world(cast, seed=self.opts["seed"])
        self.village = Village(world, Memory(os.path.join(self.folder, "memory.sqlite")), minds, seed=self.opts["seed"],
                               log_path=os.path.join(self.folder, "events.jsonl"))
        if resume:
            self.village.restore(state)
            for x in world.villagers.values():      # a save from an older ground plan: nobody is left standing in a wall
                ok = HOME_TILES[x.slot % len(HOME_TILES)] if x.place == "home" else STANDING.get(x.place, [])
                if not x.retired and (x.x, x.y) not in ok:
                    if x.place != "home" and x.place not in STANDING:
                        x.place = "home"
                    world.place_on_tile(x)
            if os.path.exists(os.path.join(self.folder, "memory.save.sqlite")):   # the working database may be ahead of the save
                self.village.memory.restore(os.path.join(self.folder, "memory.save.sqlite"))
        if self.opts["experience"]:
            ex = self.cfg.get("experience") or {}
            self.experience = Experience(self.village, self.orch, self.judge, folder=self.folder, neurons=self.opts["neurons"],
                                         **{k: ex[k] for k in ("step", "check_at", "lesson_gain") if k in ex})
            if resume:
                self.experience.load()
        if self.opts["genetics"]:
            g = dict(self.cfg.get("genetics") or {})
            if self.opts["woc"] is not None:
                g["woc"] = self.opts["woc"]
            self.genetics = Genetics(self.village, self.orch, self.judge, self.experience, folder=self.folder, config=g,
                                     load=self.load, unload=self.unload, roster=g.get("roster") or list(SPECIES), seed=self.opts["seed"])
            if resume:
                self.genetics.restore()
            self.genetics.refresh()      # everyone's chromosome from its current bias: the page draws the sprites from it
        self.log(f"{'resumed' if resume else 'started'} {self.name}: {self.village.world.time_text()}, "
                 f"{', '.join(f'{n} ({k})' for n, k in cast)}")
        return self

    # ---------- running and saving ----------
    def save(self):
        with open(os.path.join(self.folder, "state.json.tmp"), "w", encoding="utf-8") as f:
            json.dump(self.village.state(), f)
        os.replace(os.path.join(self.folder, "state.json.tmp"), os.path.join(self.folder, "state.json"))
        self.village.memory.backup(os.path.join(self.folder, "memory.save.sqlite"))
        for name, mind in self.village.minds.items():
            mind.bias.save(os.path.join(self.folder, "bias_" + name))
        if self.experience is not None:
            self.experience.save()
        if self.genetics is not None:
            self.genetics.save()

    def reload(self):
        """Back to the last save, without loading any model again: the world, memories, biases, baselines and
        genetics as they were saved. (A villager born since the save is gone again; one retired since is not brought
        back if its species was unloaded: for that, restart with the save.)"""
        with open(os.path.join(self.folder, "state.json"), encoding="utf-8") as f:
            state = json.load(f)
        living = {v["name"]: v["species"] for v in state["villagers"] if not v.get("retired")}
        if any(key not in self.lms for key in living.values()):
            raise RuntimeError("the save needs a species that is no longer loaded: restart the village to load it")
        v = self.village
        v.restore(state)
        v.memory.restore(os.path.join(self.folder, "memory.save.sqlite"))
        for name, key in living.items():
            bias = Bias.load(os.path.join(self.folder, "bias_" + name))
            if name in v.minds and v.minds[name].lm.key == key:
                v.minds[name].bias = bias
            else:
                v.minds[name] = ModelMind(name, self.lms[key], bias, trace=any(m.trace for m in v.minds.values()))
        for name in [n for n in v.minds if n not in living]:
            del v.minds[name]
        if self.experience is not None:
            self.experience.base, self.experience.good, self.experience.pending = {}, {}, {}
            self.experience.load()
        if self.genetics is not None:
            self.genetics.pregnancy, self.genetics._gen = None, None
            self.genetics.restore()
        self.log(f"loaded the save of {self.name}: {v.world.time_text()}")

    def run(self, hours, each_hour=None):
        """Headless for that many game hours, saving every game hour."""
        end = self.village.world.minute + int(hours * 60)
        while self.village.world.minute < end:
            self.village.run(minutes=min(60, end - self.village.world.minute))
            self.save()
            if each_hour:
                each_hour(self)

    def close(self):
        if self.village is not None:
            self.save()
            self.village.memory.close()
        if self.orch is not None:
            self.orch.stop()
        for lm in list(self.lms.values()):
            lm.unload()
        self.lms = {}
