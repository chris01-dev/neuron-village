"""Birth (section 5): a child that acts like a mix of both parents, in whatever species it is born into.

  nature    the parents' chromosomes are crossed and mutated, the result is expressed as directions in the child's
            species (shared_space), and each direction is realized as many small neuron pushes, with the total push
            per depth band matched to the parents'.
  nurture   the family resemblance test, which is also the guarantee. The child answers the probe prompts; blind,
            the orchestrator is shown a child reply next to unlabeled replies of parent A, parent B and the plain
            child species, and says which it most resembles. Both parents must each be picked at least a quarter of
            the time and the plain species at most 40%, and the language check must pass. A parent that is
            under-represented is imitated (steering.imitate) from its real replies, and the test is run again.
  failure   if the test still fails when gestation's time is up, the pregnancy fails. A child that resembles one
            parent only, or neither, is never delivered.

Rule 2 throughout: a parent's persona enters only as its chromosome (computed from its current bias) and its real
free-running replies to the probes. No description of anyone exists here.
"""
import random
import time

import numpy as np
import torch

from ..steering.bias import PER_SITE, SITE_NORMED
from ..steering.health import language_check
from ..steering.imitate import Imitation, Options
from ..steering.trials import rounded
from .probes import PROBES, read_persona

PARENT_MIN, PLAIN_MAX = 0.25, 0.40
PER_SITE_NEURONS, CANDIDATES, DOSE_CAP = 16, 96, 0.35


# ---------- nature ----------
def band_push(lm, side, doses):
    """How much a bias pushes in each depth band: the push sizes of the band's sites, summed. [bands]."""
    size = lm.push_size(doses)
    return [float(sum(size[s] for s in band)) for band in side.bands]


def realize(lm, side, directions, band_totals, per_site=PER_SITE_NEURONS):
    """Directions [sites, hidden] as neuron pushes: at every site of every band, the neurons whose write directions
    best add up to the site's direction (a ridge fit over the CANDIDATES best-aligned neurons, cut to the per_site
    largest doses and fitted again), scaled so that the site writes its share of the band's total push. Many small
    pushes: per_site neurons at each of twenty-odd sites. Returns (doses, mean cosine between what the pushes write
    and the direction asked for)."""
    doses, cosines = {}, []
    for b, band in enumerate(side.bands):
        share = band_totals[b] / max(1, len(band))
        for s in band:
            u = directions[s]
            if share <= 0 or float(u.norm()) == 0:
                continue
            u = u / u.norm()
            W = lm.write_dirs(s)
            W = W / W.norm(dim=1, keepdim=True).clamp(min=1e-8)            # one unit of dose writes this (dose units)
            cos = W @ u
            cand = cos.abs().topk(CANDIDATES).indices
            for keep in (per_site, None):                                   # fit, keep the largest, fit again
                A = W[cand]                                                 # [c, hidden]
                G = A @ A.T
                d = torch.linalg.solve(G + 0.05 * torch.eye(len(cand), device=G.device) * float(G.diagonal().mean()), A @ u)
                if keep:
                    cand = cand[d.abs().topk(min(keep, len(cand))).indices]
            wrote = d @ W[cand]
            d = (d * share / wrote.norm().clamp(min=1e-8)).clamp(-DOSE_CAP, DOSE_CAP)
            wrote = d @ W[cand]
            cosines.append(float(torch.nn.functional.cosine_similarity(wrote, u, dim=0)))
            for n, x in zip(cand.tolist(), d.tolist()):
                doses[(s, n)] = x
            del W
    return rounded(doses), float(np.mean(cosines)) if cosines else 0.0


def fit_budget(lm, doses):
    size = lm.push_size(doses)
    out = dict(doses)
    for s, x in enumerate(size):
        cap = SITE_NORMED if lm.sites[s].post is not None else PER_SITE
        if x > cap:
            for k in [k for k in out if k[0] == s]:
                out[k] *= cap / x
    return rounded(out)


# ---------- the family resemblance test ----------
WHICH = ('A new speaker was asked: "{prompt}"\nThe new speaker replied: """{reply}"""\n\n'
         "Here is how three other speakers answered questions:\n{samples}\n\n"
         "Which of the three does the new speaker sound most like - in voice, mood and attitude, not in topic? "
         "Answer as JSON with that speaker's number.")
SCHEMA = {"type": "object", "properties": {"speaker": {"type": "integer", "minimum": 1, "maximum": 3}},
          "required": ["speaker"], "additionalProperties": False}


def resemblance(orch, child, parent_a, parent_b, plain, seed=0, samples=3):
    """Blind: for every probe the orchestrator sees the child's reply and, unlabeled and in a shuffled order, replies
    of parent A, parent B and the plain child species (each one's reply to the same probe, then to other probes),
    and says which the child most resembles. All arguments are [(prompt, reply)] over the same probes. Returns
    {"a", "b", "plain"} as shares, and "passed"."""
    rng = random.Random(seed)
    sources = {"a": parent_a, "b": parent_b, "plain": plain}
    asks, orders = [], []
    for i, (prompt, reply) in enumerate(child):
        others = [j for j in range(len(child)) if j != i]
        order = list(sources)
        rng.shuffle(order)
        blocks = []
        for k, name in enumerate(order):
            picks = [i] + rng.sample(others, samples - 1)
            blocks.append(f"Speaker {k + 1}:\n" + "\n".join(f'- asked "{sources[name][j][0][:90]}": """{sources[name][j][1][:260]}"""' for j in picks))
        asks.append(WHICH.format(prompt=prompt, reply=reply[:400], samples="\n\n".join(blocks)))
        orders.append(order)
    out = orch.chat_many(asks, schema=SCHEMA, max_tokens=20)
    count = {"a": 0, "b": 0, "plain": 0}
    for order, o in zip(orders, out):
        count[order[min(max(int(o["json"]["speaker"]), 1), 3) - 1]] += 1
    n = max(1, len(child))
    res = {k: round(v / n, 3) for k, v in count.items()}
    res["passed"] = bool(res["a"] >= PARENT_MIN and res["b"] >= PARENT_MIN and res["plain"] <= PLAIN_MAX)
    return res


# ---------- gestation ----------
class Gestation:
    """Nurture and the guarantee, as a process that can be spread between villagers' turns. `bias` (a
    steering.bias.Bias of the child's species) holds whatever nature gave the child and is changed in place; parents =
    {"a": [(probe, reply)], "b": [...]} are the parents' personas as they act; plain = the unbiased child species'
    replies. steps() yields between chunks of GPU work (a test is about half a minute, an imitation stage up to a
    minute); only time inside the chunks counts against budget_s. When it ends, report["delivered"] is true only if
    the family resemblance test and the language check both pass."""

    def __init__(self, lm, orch, judge, bias, parents, plain, budget_s=600.0, emit=None, seed=0):
        self.lm, self.orch, self.judge, self.bias, self.parents, self.plain = lm, orch, judge, bias, parents, plain
        self.budget_s, self.say, self.seed = budget_s, emit or (lambda t: None), seed
        self.report, self.used, self._t = {"rounds": []}, 0.0, None

    def spent(self):
        return self.used + (time.time() - self._t if self._t else 0.0)

    def steps(self):
        self._t = time.time()
        for label in self._steps():
            self.used, self._t = self.spent(), None
            yield label
            self._t = time.time()
        self.used, self._t = self.spent(), None

    def test(self, label):
        self.bias.apply(self.lm)
        child = read_persona(self.lm)
        res = resemblance(self.orch, child, self.parents["a"], self.parents["b"], self.plain, seed=self.seed)
        ok, _ = language_check(self.lm, self.judge)
        res.update(language_ok=ok, label=label, seconds=round(self.spent(), 1), neurons=len(self.bias))
        self.report["rounds"].append(res)
        self.say(f"resemblance after {label}: parent A {res['a']:.0%}, parent B {res['b']:.0%}, plain species {res['plain']:.0%}; "
                 f"language {'ok' if ok else 'BROKEN'}; {'passes' if res['passed'] and ok else 'does not pass'}")
        return res, child, ok

    def _steps(self):
        bias, lm = self.bias, self.lm
        res, child, ok = self.test("nature")
        step = backs = 0
        while not (res["passed"] and ok) and self.spent() < self.budget_s:
            yield "tested"
            if not ok:   # a child that cannot talk: back off before anything else
                backs += 1
                if backs > 4:
                    break
                bias.scale(0.7, {"kind": "gestation", "why": "language check failed"})
                res, child, ok = self.test("backing off x0.7")
                continue
            step += 1
            need = "a" if res["a"] <= res["b"] else "b"
            self.say(f"nurture {step}: imitating parent {need.upper()} from its replies to the probes")
            before = dict(bias.doses)
            bias.apply(lm)
            im = Imitation(lm, self.judge, [r for _, r in self.parents[need]], prompts=[p for p, _ in self.parents[need]],
                           options=Options(budget_s=min(300.0, max(60.0, self.budget_s - self.spent())), rounds=1, prune=False))
            for label in im.steps():
                yield "nurture: " + label
                bias.apply(lm)                   # a villager's turn in between may have changed what the model wears
            out = im.done
            if not out["recipe"]:
                self.say("nurture found no recipe")
                break
            bias.add(out["recipe"], {"kind": "nurture", "toward": need, "value": out["value"], "passed": out["passed"]})
            bias.doses = fit_budget(lm, bias.doses)
            yield "nurtured"
            res, child, ok = self.test(f"nurture {step} toward parent {need.upper()} (judged value {out['value']})")
            if not ok:
                bias.replace(before, {"kind": "rollback", "why": "nurture broke the child's language"})
                yield "rolled back"
                res, child, ok = self.test("rollback")
                break
        self.report.update(delivered=bool(res["passed"] and ok), final=res, seconds=round(self.spent(), 1), child_replies=child[:6])


def gestate(lm, orch, judge, bias, parents, plain, budget_s=600.0, emit=None, seed=0):
    """A whole gestation in one go (outside the village). Returns the report."""
    g = Gestation(lm, orch, judge, bias, parents, plain, budget_s, emit, seed)
    for _ in g.steps():
        pass
    return g.report
