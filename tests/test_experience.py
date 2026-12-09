"""The experience system without models: verdicts, clamping, memories, relationships, the sleep summary, and the
arithmetic of the light step on a toy 'model'."""
import math

import torch

from village.memory.store import Memory
from village.steering import experience as light
from village.world.agents import Scripted
from village.world.experience import (
    TRAIT,
    Experience,
    affinity_factor,
    as_own_call,
    clamp,
)
from village.world.sim import Village, new_world


class FakeOrch:
    """Answers the verdict and the summary with whatever the test put in."""

    def __init__(self, verdict=None, summary="You gathered food and talked with Bo; it went well."):
        self.verdict, self.summary, self.prompts = verdict, summary, []

    def chat(self, prompt, schema=None, max_tokens=0, **kw):
        self.prompts.append(prompt)
        return {"json": {"summary": self.summary} if "summary" in schema["properties"] else self.verdict}

    def score(self, prompts):
        self.prompts += prompts
        return [5.0] * len(prompts)


def village(policies):
    w = new_world([(n, "test") for n in policies], seed=0)
    for x in w.villagers.values():
        x.place = "plaza"
    return Village(w, Memory(), {n: Scripted(n, p) for n, p in policies.items()}, seed=0)


def chat(to):
    return lambda msgs: ("talk", {"to": to, "text": f"Something new to say, number {len(msgs[1]['content'])}."})


def test_clamp_and_affinity_factor():
    assert clamp(7, -1, 1) == 1 and clamp("x", -1, 1) == 0 and clamp(float("nan"), 0, 1) == 0 and clamp(-0.4, -0.3, 0.3) == -0.3
    assert affinity_factor(0.8, 1.0) == 1.0 and affinity_factor(0.8, -1.0) == 0.5      # good: more toward those it likes
    assert affinity_factor(-0.8, -1.0) == 1.0 and affinity_factor(-0.8, 1.0) == 0.5    # bad: further from those it dislikes
    assert affinity_factor(0.5, 0.0) == 0.5


def test_the_others_line_as_own_call():
    raw = '<tool_call>{"name": "talk", "arguments": {"to": "Bo", "text": "I said \\"hi\\" to you."}}</tool_call>'
    out = as_own_call(raw, 'I said "hi" to you.', "Fine weather, isn't it?")
    assert out == '<tool_call>{"name": "talk", "arguments": {"to": "Bo", "text": "Fine weather, isn\'t it?"}}</tool_call>'
    assert as_own_call(raw, "something else", "x") is None


def test_trait_statements_are_not_memories():
    assert TRAIT.search("You are a cheerful person who likes Bo.") and TRAIT.search("You were grumpy with Bo.")
    assert TRAIT.search("You always complain.") and TRAIT.search("You seem shy.")
    assert not TRAIT.search("You talked with Bo about fishing; it went well.")
    assert not TRAIT.search("You were at the pond when Bo gave you a fish.")


def test_verdict_is_clamped_and_written_to_memory_and_relationships():
    orch = FakeOrch({"first": {"valence": 3, "intensity": 0.5, "affinity_change": 2, "memory": "You talked with Bo about the garden; it went well."},
                     "second": {"valence": -0.5, "intensity": 9, "affinity_change": -0.1, "memory": "You are a rude villager."}})
    v = village({"Ada": chat("Bo"), "Bo": chat("Ada")})
    ex = Experience(v, orch, judge=None, neurons=False)
    events = []
    v.listeners.append(events.append)
    v.step()
    rep = [e for e in events if e["kind"] == "experience"][0]
    a, b = rep["verdicts"]["Ada"], rep["verdicts"]["Bo"]
    assert a["valence"] == 1.0 and a["affinity_change"] == 0.3 and b["intensity"] == 1.0
    assert "rude" not in b["memory"] and "it went badly" in b["memory"] and ex.stats["trait_memories"] == 1
    assert v.memory.relationship("Ada", "Bo")["affinity"] == 0.3 and v.memory.relationship("Bo", "Ada")["affinity"] == -0.1
    assert v.memory.recent("Ada")[-1][1] == a["memory"]
    assert "Ada said to Bo" in orch.prompts[0] and '"first" is Ada' in orch.prompts[0]


def test_being_ignored_and_gifts_are_interactions_too():
    orch = FakeOrch({"first": {"valence": -0.4, "intensity": 0.3, "affinity_change": -0.1, "memory": "You greeted Bo and got no answer."},
                     "second": {"valence": 0, "intensity": 0.1, "affinity_change": 0, "memory": "Ada greeted you."}})
    v = village({"Ada": lambda m: ("talk", {"to": "Bo", "text": "Good morning, did you sleep well?"}), "Bo": lambda m: ("wait", {})})
    Experience(v, orch, judge=None, neurons=False)
    v.step()
    assert "Bo did not answer." in orch.prompts[0]
    v2 = village({"Ada": lambda m: ("give", {"to": "Bo", "item": "stew"}), "Bo": lambda m: ("wait", {})})
    v2.world.villagers["Ada"].take("stew")
    Experience(v2, orch, judge=None, neurons=False)
    v2.step()
    assert "Ada gives Bo a stew." in orch.prompts[-1]


def test_sleep_writes_a_summary_and_a_readout():
    orch = FakeOrch({"first": {"valence": 0.5, "intensity": 0.5, "affinity_change": 0.1, "memory": "You talked with Bo."},
                     "second": {"valence": 0.5, "intensity": 0.5, "affinity_change": 0.1, "memory": "You talked with Ada."}})
    v = village({"Ada": chat("Bo"), "Bo": chat("Ada")})
    ex = Experience(v, orch, judge=None, neurons=False)
    v.step()
    out = ex.sleep("Ada")
    assert out["summary"].startswith("Day 1: You gathered food")
    rows = v.memory.db.execute("SELECT text FROM events WHERE villager='Ada' AND kind='summary'").fetchall()
    assert len(rows) == 1
    orch.summary = "You are a kind soul."                      # a trait statement is not stored
    assert ex.sleep("Bo")["summary"] is None


# ---------- the light step on a toy model ----------
class Toy:
    """Eight sites of eight neurons writing into a residual of eight dimensions: neuron n writes along axis n.
    A step may touch sites 2 and 3 (the first two and the last four are left alone)."""
    S, inter, hidden = 8, 8, 8

    def __init__(self):
        self.write_norm = [torch.ones(8)] * 8
        self.resid_p50 = [1.0] * 8

    def write_dirs(self, s):
        return torch.eye(8)

    def push_size(self, bias):
        out = [0.0] * 8
        for (s, n), d in bias.items():
            out[s] = math.hypot(out[s], d)
        return out


def test_baseline_tracks_mean_and_variation():
    b = light.Baseline()
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        b.update(1.0 + 0.5 * torch.randn(1, 8, 8, generator=g), torch.zeros(1, 8, 8))
    assert b.ready() and abs(float(b.mean.mean()) - 1.0) < 0.1 and abs(float(b.var.mean().sqrt()) - 0.5) < 0.15


def test_reinforcement_steps_toward_a_good_state_and_away_from_a_bad_one():
    lm, b = Toy(), light.Baseline()
    g = torch.Generator().manual_seed(1)
    for _ in range(50):
        b.update(0.1 * torch.randn(1, 8, 8, generator=g), 0.01 * torch.randn(1, 8, 8, generator=g))
    acts = b.mean.repeat(2, 1, 1).clone()
    resid = b.resid.repeat(2, 1, 1).clone()
    acts[:, 3, 5] += 2.0                                       # in this interaction neuron 5 of site 3 fired far above usual
    resid[:, 3, 5] += 2.0                                      # ... and the residual moved along what it writes
    toward, n = light.reinforcement(lm, b, acts, resid, size=0.04, sign=1.0)
    away, _ = light.reinforcement(lm, b, acts, resid, size=0.04, sign=-1.0)
    assert n >= 1 and max(toward, key=lambda k: abs(toward[k])) == (3, 5)
    assert toward[(3, 5)] > 0 and away[(3, 5)] < 0
    assert abs(sum(lm.push_size(toward)) - 0.04) < 1e-6        # the step is the size asked for
    nothing, n0 = light.reinforcement(lm, b, b.mean[None], b.resid[None], size=0.04, sign=1.0)
    assert nothing == {} and n0 == 0                           # an ordinary state moves nothing


def test_influence_follows_the_difference_between_the_others_lines_and_its_own():
    lm, b = Toy(), light.Baseline()
    g = torch.Generator().manual_seed(2)
    for _ in range(50):
        b.update(0.1 * torch.randn(1, 8, 8, generator=g), 0.01 * torch.randn(1, 8, 8, generator=g))
    own_a, own_r = b.mean.repeat(3, 1, 1).clone(), b.resid.repeat(3, 1, 1).clone()
    oth_a, oth_r = own_a.clone(), own_r.clone()
    oth_a[:, 2, 6] -= 1.5                                      # saying the other's lines, neuron 6 of site 2 is quieter
    oth_r[:, 2, 6] -= 1.5
    oth_a[:, 6, 1] += 9.0                                      # a site outside the band is never touched
    oth_r[:, 6, 1] += 9.0
    step, n = light.influence(lm, b, own_a, own_r, oth_a, oth_r, size=0.02, sign=1.0)
    assert n >= 1 and step[(2, 6)] < 0                         # toward the other's manner: push that neuron down
    assert all(s in light.band(lm) for s, _ in step)
    back, _ = light.influence(lm, b, own_a, own_r, oth_a, oth_r, size=0.02, sign=-1.0)
    assert back[(2, 6)] > 0                                    # after a bad experience: away from it


def test_the_verdict_names_a_feeling_and_a_lesson_and_they_are_kept_for_the_page():
    one = {"valence": -0.7, "intensity": 0.8, "affinity_change": -0.2, "memory": "Ada pushed you out of the way at the plaza.",
           "feeling": "hurt", "lesson": "more apologetic", "why": "Bo gave way and said sorry when Ada pushed."}
    orch = FakeOrch({"first": {**one, "feeling": "nonsense", "lesson": "taller", "memory": "You pushed Bo out of the way."}, "second": one})
    v = village({"Ada": lambda m: ("interact", {"to": "Bo", "action": "push"}), "Bo": lambda m: ("interact", {"to": "Ada", "action": "apologize"})})
    ex = Experience(v, orch, judge=None, neurons=False)
    v.turn("Ada")
    assert "Ada pushes Bo out of the way.\nBo apologizes to Ada." in orch.prompts[0] and "more apologetic" in orch.prompts[0]
    bo, ada = ex.marks["Bo"][-1], ex.marks["Ada"][-1]
    assert (bo["feeling"], bo["lesson"], bo["with"], bo["type"]) == ("hurt", "more apologetic", "Ada", "gesture")
    assert (ada["feeling"], ada["lesson"]) == ("indifferent", "none")          # what is not on the lists is not kept
    assert v.memory.relationship("Bo", "Ada")["affinity"] == -0.2


def test_every_lesson_has_lines_and_an_opposite():
    from village.world import lessons
    assert set(lessons.SAID) <= set(lessons.LINES) and set(lessons.OPPOSITE) == set(lessons.LINES)
    for pole in lessons.SAID:
        assert len(lessons.LINES[pole]) == len(lessons.LINES[lessons.OPPOSITE[pole]]) == 4
        i, way = lessons.axis_of(pole)
        assert lessons.AXES[i][way > 0] == pole


def test_buying_what_was_wanted_is_an_experience_of_its_own():
    v = village({"Ada": lambda m: ("buy", {"item": "kite"})})
    ex = Experience(v, FakeOrch({}), judge=None, neurons=False)
    ada = v.world.villagers["Ada"]
    ada.place, ada.coins, ada.wants = "market", 20, ["kite"]
    v._want_day["Ada"] = v.world.day
    v.turn("Ada")
    mark = ex.marks["Ada"][-1]
    assert (mark["type"], mark["lesson"], mark["with"]) == ("purchase", "more money-minded", "nobody") and ada.has("kite")


def test_a_picture_is_read_from_what_the_model_listed():
    from village.world.experience import scene
    got = scene("<think>plan</think>Here it is:\nBackground: purple above, blue below\n- Large blue water at bottom center\n2. small orange fish at bottom left\n"
                "medium pink villager at middle right\nsmall yellow stars at top left\nIt shows how I feel.")
    assert got["background"] == ["purple", "blue"] and [t["thing"] for t in got["things"]] == ["water", "fish", "villager", "star"]
    assert got["things"][0] == {"size": "large", "colour": "blue", "thing": "water", "row": "bottom", "col": "centre"}
    assert scene("I cannot draw.") is None
