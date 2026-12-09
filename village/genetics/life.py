"""The genetic algorithm in the running village (section 5): fitness every village day, pairing by mutual proposal,
gestation spread between turns, birth, retirement, and the species swap.

It listens to the village's events and does its long work in work(), which the scheduler calls between turns:
one chunk of the pregnancy (a probe reading, a test, a stage of imitation) every few turns, so the village keeps
moving while a child is on the way.

  fitness       0..1 per villager per day: how well it met its needs (the day's mean of its needs), how others feel
                about it (their affinity toward it) and its language health. A villager whose language is broken
                scores 0.
  selection     the fitter half is eligible. A pair forms when two eligible villagers with mutual affinity have both
                chosen propose_family (within a day of each other), no child is on the way, and the last birth was
                at least a few days ago.
  consensus     the Wisdom of Crowds chromosome, the average of the fittest half: logged each day, a mutation source
                at birth, switchable (woc=False) so runs with and without it can be compared.
  convergence   when the village's chromosomes have become too alike, the next birth mutates more genes.
  birth         genetics.birth. The child's species is usually the retiring parent's (nothing is loaded), sometimes
                the other parent's or one from the list that is not in the village.
  retiring      the parent with the lower fitness (the older on a tie) is archived: chromosome, bias, memories and
                lineage. The child takes its home and starts with no memories except who its parents are.
"""
import json
import os
import random
import time

import numpy as np
import torch

from ..shared_space import space
from ..steering.bias import Bias
from ..world.agents import ModelMind
from . import chromosome as ch
from .birth import Gestation, band_push, nature
from .probes import read_persona

NAMES = ["Nib", "Faye", "Odo", "Wren", "Kit", "Sol", "Juno", "Bram", "Tavi", "Moss", "Lark", "Pim", "Rue", "Ash", "Dell",
         "Fern", "Hob", "Ivy", "Jem", "Lux"]
DEFAULTS = {"enabled": True, "birth_every_days": 3, "affinity_min": 0.15, "gestation_seconds": 600, "spread_turns": 6, "arrange_after_days": 2,
            "min_age_days": 1, "species": {"retiring_parent": 0.6, "other_parent": 0.2, "new": 0.2}, "woc": True,
            "new_species_free_gb": 7.0}


class Genetics:
    def __init__(self, village, orch, judge, experience=None, folder=None, config=None, load=None, unload=None, roster=(), seed=0):
        """load(species key) -> LM and unload(LM) are how a species enters and leaves the GPU; roster lists the species
        a child may be born into."""
        self.v, self.orch, self.judge, self.ex, self.folder = village, orch, judge, experience, folder
        self.cfg = {**DEFAULTS, **(config or {})}
        self.cfg["species"] = {**DEFAULTS["species"], **((config or {}).get("species") or {})}
        self.load, self.unload, self.roster = load, unload, list(roster)
        self.rng, self.np_rng = random.Random(seed), np.random.default_rng(seed)
        self.fitness, self.parts = {}, {}
        self.day_needs = {}                  # villager -> [sum of mean need, samples] for the running day
        self.chromosomes = {}                # villager -> ch.Chromosome, as of the last fitness day
        self.tables = {}                     # villager -> its gene table [bands, themes] (signed means), for display
        self.consensus = None
        self.last_birth_day, self.births, self.failed = -10 ** 6, [], []
        self.pregnancy, self._gen, self._since = None, None, 0
        self.lineage = {}                    # villager -> {"parents", "species", "born", "retired"}
        self._sides, self._anchors = {}, None
        self.history = []                    # per day: fitness, convergence, mutation rate
        village.listeners.append(self.on_event)
        village.between.append(self.work)
        for name, x in village.world.villagers.items():
            self.lineage.setdefault(name, {"parents": list(x.parents), "species": x.species, "born": x.born, "retired": None})

    # ---------- small helpers ----------
    def say(self, text):
        self.v.emit("genetics", text=text)

    def living(self):
        return [n for n, x in self.v.world.villagers.items() if not x.retired and n in self.v.minds]

    def side(self, key):
        """A species' side of the shared space. One at a time on the GPU: a side with every site touched is over a
        gigabyte, and six villagers plus the orchestrator are loaded next to it."""
        if key not in self._sides:
            for k in list(self._sides):
                del self._sides[k]
            torch.cuda.empty_cache()
            self._sides[key] = space.Side(key)
        return self._sides[key]

    def genes(self, side):
        if self._anchors is None:
            self._anchors = [a["theme"] for a in space.load_anchors()]
        return ch.gene_index(self._anchors, side.fit)

    def gene_index(self, name):
        """Which columns of a chromosome make up each theme's genes (the same for every species: the anchors are shared)."""
        return self.genes(self.side(self.v.minds[name].lm.key))

    def chromosome_of(self, name):
        mind = self.v.minds[name]
        side = self.side(mind.lm.key)
        values = side.chromosome(mind.lm.bias_vectors(mind.bias.doses)).cpu().numpy()
        x = self.v.world.villagers[name]
        return ch.Chromosome(values, self.fitness.get(name, 0.0), self.v.world.day - x.born, {"name": name, "species": x.species})

    def refresh(self, names=None):
        """The chromosomes (of everyone, or of the named) recomputed from the current biases, with their gene tables."""
        living = self.living()
        for n in (names or living):
            c = self.chromosome_of(n)
            self.chromosomes[n] = c
            self.tables[n] = ch.gene_means(c.values, self.gene_index(n)).round(5).tolist()
        for n in [n for n in self.chromosomes if n not in living]:
            self.chromosomes.pop(n)

    # ---------- events ----------
    def on_event(self, e):
        if e["kind"] == "turn":
            x = self.v.world.villagers[e["name"]]
            s = self.day_needs.setdefault(e["name"], [0.0, 0])
            s[0] += sum(x.needs.values()) / len(x.needs)
            s[1] += 1
        elif e["kind"] == "day":
            self.new_day()
        elif e["kind"] == "proposal" and e.get("mutual"):
            self.try_pair(e["from"], e["to"])

    # ---------- fitness, consensus, convergence ----------
    def new_day(self):
        w, mem = self.v.world, self.v.memory
        names = self.living()
        for n in names:
            total, count = self.day_needs.get(n, [0.0, 0])
            needs = (total / count / 100.0) if count else sum(w.villagers[n].needs.values()) / len(w.villagers[n].needs) / 100.0
            feel = [mem.relationship(o, n) for o in names if o != n]
            feel = [r["affinity"] for r in feel if r]
            social = (sum(feel) / len(feel) + 1.0) / 2.0 if feel else 0.5
            lang = (self.ex.language.get(n) if self.ex is not None else None) or {"ok": True, "coherent": 10.0}
            health = max(0.0, min(1.0, lang["coherent"] / 10.0))
            self.parts[n] = {"needs": round(needs, 3), "social": round(social, 3), "language": round(health, 3), "ok": bool(lang["ok"])}
            self.fitness[n] = round(0.0 if not lang["ok"] else 0.5 * needs + 0.3 * social + 0.2 * health, 4)
        self.day_needs = {}
        self.refresh()
        chroms = list(self.chromosomes.values())
        self.consensus = ch.consensus(chroms) if chroms else None
        conv, rate = ch.convergence(chroms), ch.mutation_rate(chroms)
        row = {"day": w.day, "fitness": dict(self.fitness), "parts": dict(self.parts), "convergence": round(conv, 3),
               "mutation_rate": rate, "eligible": self.eligible()}
        if self.consensus is not None and names:
            table = ch.gene_strengths(self.consensus, self.gene_index(names[0]))
            row["consensus_strongest"] = [[int(b), ch.NAMES[int(t)], round(float(table[b, t]), 4)]
                                          for b, t in zip(*np.unravel_index(np.argsort(-table, axis=None)[:5], table.shape))]
            if self.folder:
                os.makedirs(os.path.join(self.folder, "consensus"), exist_ok=True)
                np.save(os.path.join(self.folder, "consensus", f"day{w.day:03d}.npy"), self.consensus)
        self.history.append(row)
        self.v.emit("fitness", **row)
        # proposals nobody returned within a day are refusals: an interaction like any other
        for (a, b), minute in list(w.proposals.items()):
            if w.minute - minute >= 1440:
                del w.proposals[(a, b)]
                if a in names and b in names and (b, a) not in w.proposals:
                    self.v.emit("interaction", type="refused", participants=[a, b], place=w.villagers[a].place,
                                transcript=[(a, f"I would like to start a family with you, {b}.")], _captures=[])
        self.arrange()
        self.save()

    def arrange(self):
        """The fallback for villages in which nobody proposes. Measured: in the first village day and a half the
        six founders never both chose propose_family (small models seldom pick a tool no need points to). So when no
        pair has formed by itself for arrange_after_days (0 = never), the two eligible villagers who like each other
        most are paired at the day's start, if their affinity is mutual at all. The event says the pair was arranged."""
        w, mem, cfg = self.v.world, self.v.memory, self.cfg
        wait = cfg.get("arrange_after_days") or 0
        if not cfg["enabled"] or not wait or self.pregnancy is not None:
            return
        if w.day - max(self.last_birth_day, 1) < max(wait, cfg["birth_every_days"]):
            return
        el = self.eligible()
        pairs = []
        for i, a in enumerate(el):
            for b in el[i + 1:]:
                ra, rb = mem.relationship(a, b), mem.relationship(b, a)
                if ra and rb and min(ra["affinity"], rb["affinity"]) >= cfg["affinity_min"]:
                    pairs.append((min(ra["affinity"], rb["affinity"]), a, b))
        if pairs:
            _, a, b = max(pairs)
            self.say(f"nobody has proposed for {wait} days: {a} and {b}, who like each other most, are paired")
            self.start(a, b, arranged=True)

    def eligible(self):
        """The fitter half (ties included) of those old enough."""
        names = [n for n in self.living() if n in self.fitness]
        if not names:
            return []
        cut = sorted((self.fitness[n] for n in names), reverse=True)[max(0, (len(names) + 1) // 2 - 1)]
        return [n for n in names if self.fitness[n] >= cut and self.fitness[n] > 0
                and self.v.world.day - self.v.world.villagers[n].born >= self.cfg["min_age_days"]]

    # ---------- selection ----------
    def try_pair(self, a, b):
        w, mem, cfg = self.v.world, self.v.memory, self.cfg
        why = None
        if not cfg["enabled"]:
            why = "genetics is off"
        elif self.pregnancy is not None:
            why = "a child is already on the way"
        elif w.day - self.last_birth_day < cfg["birth_every_days"]:
            why = f"the last birth was {w.day - self.last_birth_day} days ago"
        elif not self.fitness:
            why = "no fitness yet (the first village day has not ended)"
        elif a not in self.eligible() or b not in self.eligible():
            why = "not both among the fitter half"
        else:
            ra, rb = mem.relationship(a, b), mem.relationship(b, a)
            if not ra or not rb or min(ra["affinity"], rb["affinity"]) < cfg["affinity_min"]:
                why = "their affinity is not mutual enough"
        if why:
            self.say(f"{a} and {b} proposed to each other, but no pair forms: {why}")
            return False
        w.proposals.pop((a, b), None)
        w.proposals.pop((b, a), None)
        self.start(a, b)
        return True

    def start(self, a, b, arranged=False):
        """A pair has formed: the pregnancy begins."""
        w = self.v.world
        fa, fb = self.fitness.get(a, 0.0), self.fitness.get(b, 0.0)
        if fa != fb:
            retiring = a if fa < fb else b
        else:   # the older on a tie
            retiring = a if w.villagers[a].born <= w.villagers[b].born else b
        self.pregnancy = {"a": a, "b": b, "retiring": retiring, "started_day": w.day, "started_minute": w.minute, "stage": "starting",
                          "arranged": arranged}
        self._gen, self._since = self.carry(), 0
        for n, o in ((a, b), (b, a)):
            self.v.remember(n, f"You and {o} are starting a family.", who=o, valence=0.6, importance=0.9)
        self.v.emit("pregnancy", **{k: x for k, x in self.pregnancy.items()})

    # ---------- the pregnancy, one chunk at a time ----------
    def work(self):
        if self._gen is None:
            return
        self._since += 1
        if self._since < self.cfg["spread_turns"]:
            return
        self._since = 0
        t0 = time.time()
        self.v.status = f"a child is on the way ({self.pregnancy['a']} × {self.pregnancy['b']}), after: {self.pregnancy.get('stage') or 'starting'}"
        try:
            self.pregnancy["stage"] = next(self._gen)
        except StopIteration:
            self._gen = None
        finally:
            self.v.status = ""
        if self.pregnancy is not None:
            self.pregnancy["gpu_seconds"] = round(self.pregnancy.get("gpu_seconds", 0.0) + time.time() - t0, 1)

    def finish(self):
        """Runs what is left of a pregnancy without waiting for turns (tests, the end of a run)."""
        while self._gen is not None:
            self._since = self.cfg["spread_turns"]
            self.work()

    def pick_species(self, retiring, other):
        w, cfg = self.v.world, self.cfg["species"]
        r = self.rng.random()
        loaded = {m.lm.key for m in self.v.minds.values()}
        new = [k for k in self.roster if k not in loaded]
        if r < cfg["new"] and new and self.load is not None:
            free = torch.cuda.mem_get_info()[0] / 2 ** 30 if torch.cuda.is_available() else 0.0
            if free >= self.cfg["new_species_free_gb"]:
                return self.rng.choice(new), "a species new to the village"
        if r < cfg["new"] + cfg["other_parent"]:
            return w.villagers[other].species, "the other parent's species"
        return w.villagers[retiring].species, "the retiring parent's species"

    def carry(self):
        p, w, minds = self.pregnancy, self.v.world, self.v.minds
        a, b, retiring = p["a"], p["b"], p["retiring"]
        other = b if retiring == a else a
        t0 = time.time()
        # 1. both parents as they are now: chromosome, push per depth band, replies to the probes
        par = {}
        for tag, n in (("a", a), ("b", b)):
            mind = minds[n]
            mind.wear()
            side = self.side(mind.lm.key)
            par[tag] = {"name": n, "species": mind.lm.key, "doses": dict(mind.bias.doses),
                        "chrom": side.chromosome(mind.lm.bias_vectors(mind.bias.doses)).cpu().numpy(),
                        "bands": band_push(mind.lm, side, mind.bias.doses)}
            yield f"recording {n}"
            mind.wear()
            par[tag]["replies"] = read_persona(mind.lm)
            yield f"recorded {n}"
        # 2. the child's species
        key, why = self.pick_species(retiring, other)
        loaded = {m.lm.key: m.lm for m in minds.values()}
        fresh = key not in loaded
        lm = self.load(key) if fresh else loaded[key]
        p.update(child_species=key, species_why=why)
        self.say(f"{a} and {b} are expecting; the child will be a {key} ({why})")
        yield "species chosen"
        lm.set_bias({})
        plain = read_persona(lm)
        yield "plain species read"
        # 3. nature: what each parent gives, as its own part (and a direct neuron-level cross where the species allows)
        side = self.side(key)
        rate = ch.mutation_rate(list(self.chromosomes.values())) if self.chromosomes else ch.MUTATION_RATE
        cands, info = nature(lm, side, self.genes(side), par["a"], par["b"], self.np_rng,
                             consensus=self.consensus if self.cfg["woc"] else None, rate=rate)
        child_values = info.pop("values")
        bias = Bias(key, meta={"parents": [a, b], "born_day": None})
        yield "nature"
        # 4-6. nurture, and the guarantee
        parents = {"a": par["a"]["replies"], "b": par["b"]["replies"]}
        g = Gestation(lm, self.orch, self.judge, bias, parents, plain, candidates=cands, budget_s=self.cfg["gestation_seconds"],
                      emit=lambda t: self.say(f"gestation ({a} x {b}): {t}"), seed=len(self.births) + len(self.failed))
        for label in g.steps():
            yield "gestation: " + label
        nature_info = {**info, "candidates": [c["label"] for c in cands], "picked": g.report.get("candidate")}
        rep = {"parents": [a, b], "parent_species": [par["a"]["species"], par["b"]["species"]], "child_species": key,
               "species_why": why, "nature": nature_info, "rounds": g.report["rounds"], "final": g.report["final"],
               "weights": g.report["weights"],
               "delivered": g.report["delivered"], "gestation_gpu_seconds": g.report["seconds"],
               "started_day": p["started_day"], "ended_day": w.day, "wall_seconds": round(time.time() - t0), "arranged": p.get("arranged", False)}
        if g.report["delivered"]:
            self.deliver(rep, lm, bias, par, retiring, child_values)
        else:
            self.failed.append(rep)
            if fresh and self.unload is not None:
                self.unload(lm)
            for n, o in ((a, b), (b, a)):
                self.v.remember(n, f"The family you and {o} hoped for did not come to be.", who=o, valence=-0.4, importance=0.8)
            self.v.emit("pregnancy_failed", **rep)
            self.last_birth_day = w.day          # the same wait applies before the next attempt
        self.pregnancy = None
        self.save()

    # ---------- birth and retirement ----------
    def deliver(self, rep, lm, bias, par, retiring, child_values=None):
        w, minds, mem = self.v.world, self.v.minds, self.v.memory
        a, b = rep["parents"]
        used = set(w.villagers) | set(self.lineage)
        name = next(n for n in NAMES + [f"V{i}" for i in range(1000)] if n not in used)
        old = w.villagers[retiring]
        # the retiring parent: chromosome, bias, memories and lineage go to the archive
        tag = "a" if retiring == a else "b"
        archive = {"name": retiring, "species": old.species, "retired_day": w.day, "born": old.born, "parents": list(old.parents),
                   "fitness": self.fitness.get(retiring), "child": name, "bias": [[s, n, round(d, 6)] for (s, n), d in sorted(minds[retiring].bias.doses.items())],
                   "memories": mem.forget(retiring), "relationships": mem.relationships(retiring)}
        if self.folder:
            os.makedirs(os.path.join(self.folder, "archive"), exist_ok=True)
            with open(os.path.join(self.folder, "archive", retiring + ".json"), "w", encoding="utf-8") as f:
                json.dump(archive, f, ensure_ascii=False)
            np.save(os.path.join(self.folder, "archive", retiring + ".chromosome.npy"), par[tag]["chrom"])
            minds[retiring].bias.save(os.path.join(self.folder, "archive", retiring + ".bias"))
        old.retired, old.asleep = True, False
        old_lm = minds.pop(retiring).lm
        self.lineage[retiring]["retired"] = w.day
        if self.ex is not None:
            for d in (self.ex.base, self.ex.good, self.ex.pending, self.ex.language):
                d.pop(retiring, None)
        # the child: its parent's home, no memories except who its parents are
        child = w.add(name, lm.key, slot=old.slot, born=w.day, parents=(a, b))
        bias.meta.update(name=name, born_day=w.day)
        minds[name] = ModelMind(name, lm, bias)
        self.lineage[name] = {"parents": [a, b], "species": lm.key, "born": w.day, "retired": None,
                              "resemblance": {k: rep["final"][k] for k in ("a", "b", "plain")}}
        self.refresh([name])
        if self.folder:
            bias.save(os.path.join(self.folder, "bias_" + name))
        other = b if retiring == a else a
        self.v.remember(other, f"Your child {name} was born. {retiring} has left the village.", who=name, valence=0.7, importance=1.0)
        if old_lm is not lm and not any(m.lm is old_lm for m in minds.values()) and self.unload is not None:
            self.unload(old_lm)                  # the species swap: nobody of that species is left
        self.last_birth_day = w.day
        rep.update(child=name, retired=retiring)
        self.births.append(rep)
        self.v.emit("birth", **rep, home=child.slot)

    # ---------- saving ----------
    def state(self):
        return {"fitness": self.fitness, "parts": self.parts, "last_birth_day": self.last_birth_day, "births": self.births,
                "failed": self.failed, "lineage": self.lineage, "history": self.history[-60:],
                "pending": [self.pregnancy["a"], self.pregnancy["b"]] if self.pregnancy else None}

    def save(self):
        if self.folder:
            os.makedirs(self.folder, exist_ok=True)
            with open(os.path.join(self.folder, "genetics.json"), "w", encoding="utf-8") as f:
                json.dump(self.state(), f, ensure_ascii=False, default=str)

    def restore(self):
        path = os.path.join(self.folder or "", "genetics.json")
        if not self.folder or not os.path.exists(path):
            return
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        self.fitness, self.parts, self.last_birth_day = s["fitness"], s["parts"], s["last_birth_day"]
        self.births, self.failed, self.lineage, self.history = s["births"], s["failed"], s["lineage"], s["history"]
        if s.get("pending") and all(n in self.living() for n in s["pending"]):   # a pregnancy interrupted by a save starts over
            self.start(*s["pending"])
