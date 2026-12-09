"""Fitness, eligibility and pairing in the village, with scripted villagers and made-up chromosomes (no GPU)."""
import numpy as np

from village.genetics import chromosome as ch
from village.genetics.life import Genetics
from village.memory.store import Memory
from village.world.agents import Scripted
from village.world.sim import Village, new_world


class Life(Genetics):
    """Genetics without models: every villager's chromosome is made up, and a pregnancy is only recorded."""

    def chromosome_of(self, name):
        rng = np.random.default_rng(abs(hash(name)) % 1000)
        return ch.Chromosome(rng.standard_normal((4, 40)).astype(np.float32), self.fitness.get(name, 0.0))

    def gene_index(self, name):
        themes = [t for t in ch.NAMES for _ in range(2)][:40]
        return {t: np.array([j for j, x in enumerate(themes) if x == t] or [0]) for t in ch.NAMES}

    def start(self, a, b, arranged=False):
        self.started = (a, b)
        self.arranged = arranged
        self.pregnancy = {"a": a, "b": b}


def village(n=4, proposer=None):
    names = ["Ada", "Bo", "Cy", "Di", "Eve", "Fox"][:n]
    w = new_world([(x, "test") for x in names], seed=0)
    for x in w.villagers.values():
        x.place = "plaza"
    policies = {x: (lambda m: ("wait", {})) for x in names}
    policies.update(proposer or {})
    v = Village(w, Memory(), {x: Scripted(x, p) for x, p in policies.items()}, seed=0)
    g = Life(v, orch=None, judge=None, config={"birth_every_days": 2, "affinity_min": 0.15, "min_age_days": 0})
    return v, g


def day(v, g, needs):
    """One village day in which each villager's needs sat at the given level."""
    for name, level in needs.items():
        for k in v.world.villagers[name].needs:
            v.world.villagers[name].needs[k] = level
        g.on_event({"kind": "turn", "name": name})
    g.new_day()


def test_fitness_combines_needs_affinity_and_language():
    v, g = village()
    v.memory.meet("Bo", "Ada", 0, 0.5, 0.3)                 # Bo likes Ada
    v.memory.meet("Cy", "Ada", 0, 0.5, 0.3)
    v.memory.meet("Ada", "Di", 0, -0.5, -0.3)               # Ada dislikes Di
    day(v, g, {"Ada": 80, "Bo": 80, "Cy": 40, "Di": 80})
    assert g.fitness["Ada"] > g.fitness["Bo"] > g.fitness["Di"]          # liked > neutral > disliked, at equal needs
    assert g.fitness["Bo"] > g.fitness["Cy"]                              # needs kept up > needs neglected
    assert abs(g.fitness["Bo"] - (0.5 * 0.8 + 0.3 * 0.5 + 0.2 * 1.0)) < 1e-6
    assert set(g.eligible()) == {"Ada", "Bo"}                            # the fitter half


def test_broken_language_scores_zero():
    v, g = village()

    class Ex:
        language = {"Bo": {"ok": False, "coherent": 2.0}}
    g.ex = Ex()
    day(v, g, {"Ada": 80, "Bo": 90, "Cy": 60, "Di": 50})
    assert g.fitness["Bo"] == 0.0 and "Bo" not in g.eligible()


def test_a_pair_needs_fitness_mutual_affinity_and_a_gap_since_the_last_birth():
    v, g = village()
    day(v, g, {"Ada": 90, "Bo": 85, "Cy": 40, "Di": 30})
    assert not g.try_pair("Ada", "Bo")                                   # no affinity yet
    v.memory.meet("Ada", "Bo", 0, 0.5, 0.3)
    assert not g.try_pair("Ada", "Bo")                                   # not mutual
    v.memory.meet("Bo", "Ada", 0, 0.5, 0.3)
    assert not g.try_pair("Ada", "Cy")                                   # Cy is not among the fitter half
    g.last_birth_day = v.world.day - 1
    assert not g.try_pair("Ada", "Bo")                                   # too soon after the last birth
    g.last_birth_day = -100
    assert g.try_pair("Ada", "Bo") and g.started == ("Ada", "Bo")
    assert not g.try_pair("Ada", "Bo")                                   # a child is already on the way


def test_mutual_proposals_in_the_village_form_the_pair():
    v, g = village(4, proposer={"Ada": lambda m: ("propose_family", {"to": "Bo"}), "Bo": lambda m: ("propose_family", {"to": "Ada"})})
    day(v, g, {"Ada": 90, "Bo": 85, "Cy": 40, "Di": 30})
    v.memory.meet("Ada", "Bo", 0, 0.5, 0.3)
    v.memory.meet("Bo", "Ada", 0, 0.5, 0.3)
    v.step()
    assert not hasattr(g, "started")                                     # one proposal is not a pair
    v.step()
    assert g.started == ("Bo", "Ada") and not v.world.proposals
    assert "proposed starting a family" in " ".join(t for _, t in v.memory.recent("Bo"))


def test_a_proposal_nobody_returns_becomes_a_refusal():
    v, g = village(4, proposer={"Ada": lambda m: ("propose_family", {"to": "Bo"})})
    events = []
    v.listeners.append(events.append)
    v.step()
    v.world.minute += 1500
    day(v, g, {"Ada": 90, "Bo": 85, "Cy": 40, "Di": 30})
    hit = [e for e in events if e["kind"] == "interaction"]
    assert len(hit) == 1 and hit[0]["type"] == "refused" and hit[0]["participants"] == ["Ada", "Bo"] and not v.world.proposals


def test_the_lower_fitness_parent_retires_the_older_on_a_tie():
    v, g = village()
    g.fitness = {"Ada": 0.7, "Bo": 0.6}
    g.carry = lambda: iter(())                                            # no models: the pregnancy itself is not run
    Genetics.start(g, "Ada", "Bo")
    assert g.pregnancy["retiring"] == "Bo"
    g.fitness = {"Ada": 0.6, "Bo": 0.6}
    v.world.villagers["Bo"].born = 0
    v.world.villagers["Ada"].born = 3
    Genetics.start(g, "Ada", "Bo")
    assert g.pregnancy["retiring"] == "Bo"                               # the older


def test_when_nobody_proposes_the_two_who_like_each_other_most_are_paired():
    v, g = village()
    g.cfg["arrange_after_days"] = 2
    v.memory.meet("Ada", "Bo", 0, 0.5, 0.3)
    v.memory.meet("Bo", "Ada", 0, 0.5, 0.2)
    day(v, g, {"Ada": 90, "Bo": 85, "Cy": 40, "Di": 30})        # day 1: too early
    assert not hasattr(g, "started")
    v.world.minute += 2 * 1440
    day(v, g, {"Ada": 90, "Bo": 85, "Cy": 40, "Di": 30})
    assert g.started == ("Ada", "Bo") and g.arranged


def test_nobody_is_paired_without_mutual_affinity():
    v, g = village()
    g.cfg["arrange_after_days"] = 2
    v.memory.meet("Ada", "Bo", 0, 0.5, 0.3)                     # Bo holds nothing toward Ada
    v.world.minute += 3 * 1440
    day(v, g, {"Ada": 90, "Bo": 85, "Cy": 40, "Di": 30})
    assert not hasattr(g, "started")
