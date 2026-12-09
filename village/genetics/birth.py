"""Birth (section 5): a child that acts like a mix of both parents, in whatever species it is born into.

  nature    the parents' chromosomes are crossed and mutated, the result is expressed as directions in the child's
            species (shared_space), and each direction is realized as many small neuron pushes, with the total push
            per depth band matched to the parents'. What each parent contributes is kept as its own part, so the
            two can be weighed against each other afterwards. A parent of the child's own species also gives a
            second candidate: its neurons crossed in directly.
  nurture   the family resemblance test, which is also the guarantee. The child answers the probe prompts; blind,
            the orchestrator is shown a child reply next to unlabeled replies of parent A, parent B and the plain
            child species, and says which it most resembles. Both parents must each be picked at least a quarter of
            the time and the plain species at most 40%, and the language check must pass. For a parent that is
            under-represented, first its part is weighed up against the other's (a test costs seconds), then it is
            imitated (steering.imitate) from its real replies, and the test is run again.
  failure   if the test still fails when gestation's time is up, the pregnancy fails. A child that resembles one
            parent only, or neither, is never delivered.

Rule 2 throughout: a parent's persona enters only as its chromosome (computed from its current bias) and its real
free-running replies to the probes. No description of anyone exists here.

Measured on the first cross-architecture child (Gruff on Ministral x Lull on a Qwen tune, born a Granite): nature
alone gave parent A 57%, parent B 0%, the plain species 43%: one parent's manner crossed the species gap by its
chromosome and the other's did not show, and two short imitation runs toward B only reached 13%. Hence the parts
and their weights, and the longer imitation.
"""
import random
import time

import numpy as np
import torch

from ..shared_space.themes import NAMES
from ..steering.bias import PER_SITE, SITE_NORMED
from ..steering.health import d4_line, healthy, language_check
from ..steering.imitate import Imitation, Options
from ..steering.trials import rounded
from ..world.spoken import Spoken, tool_check
from . import chromosome as ch
from .probes import read_persona

PARENT_MIN, PLAIN_MAX = 0.25, 0.40
PER_SITE_NEURONS, CANDIDATES, DOSE_CAP = 16, 96, 0.35
HELD_OUT = 5              # every fifth probe is never imitated (24 of 30 are, the least imitation takes): the test
                          # on those six is the honest one
# Each parent gives about half its genes, so its part carries about half its push. Measured (Gruff x Lull born a
# Granite): at that strength the child was the plain species to the judge (A 3%, B 10%, plain 87%), while either
# parent's whole chromosome alone was unmistakable (plain 0% and 7%): a manner shows only above some strength. So the
# parts start weighed up to a whole persona between them and the test moves the weights from there. On the same
# pair the balance found by weighing alone still read as the plain species (A 23%, B 17%, plain 60%) and more
# strength broke language; after one imitation of the weaker parent (judged value 4.2) two weighings found a child
# picked as A 57%, B 33%, plain 10% with every probe reply healthy. So: a few weighings, then imitation, then weigh.
START = 1.4
MAX_MOVES, W_MAX = 6, 5.0
PROBES_HEALTHY = 0.85     # share of a child's probe replies that must pass the health rule  # weighings of the parents' parts in one gestation, and the most a part is weighed up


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


def mixed(parts, weights):
    """The parents' parts added up at the given weights: {"a": doses, "b": doses}, {"a": w, "b": w} -> doses."""
    out = {}
    for tag, part in parts.items():
        for k, d in part.items():
            out[k] = out.get(k, 0.0) + weights[tag] * d
    return out


def nature(lm, side, genes, A, B, rng, consensus=None, rate=ch.MUTATION_RATE):
    """Step 3. A and B are the parents as recorded: {"species", "doses", "chrom" [bands, anchors], "bands" [push per
    depth band]}. Their chromosomes are crossed gene by gene and mutated; what the child takes from A and what it
    takes from B are expressed in the child's species and realized separately, each with its share of that parent's
    push per band. Returns (candidates, info): candidates = [{"label", "a": doses, "b": doses}], the first from the
    chromosomes alone, and one more when a parent is of the child's own species (its neurons scaled by its share:
    a direct neuron-level cross)."""
    values, plan = ch.crossover(A["chrom"], B["chrom"], genes, rng)
    after, mutated = ch.mutate(values, genes, rng, rate=rate, consensus=consensus)
    delta = after - values
    W = np.zeros_like(values)                                   # per column: the share of the gene taken from A
    for j, t in enumerate(NAMES):
        W[:, genes[t]] = plan[:, j][:, None]
    from_a = W * A["chrom"] + np.where(W >= 0.5, delta, 0.0)    # a mutated gene stays with whoever gave most of it
    from_b = (1.0 - W) * B["chrom"] + np.where(W < 0.5, delta, 0.0)
    share = ch.parent_share(plan)
    band_a = [float(plan[b].mean()) for b in range(plan.shape[0])]
    parts, cos = {}, {}
    for tag, vals, p, bs in (("a", from_a, A, band_a), ("b", from_b, B, [1.0 - x for x in band_a])):
        parts[tag], cos[tag] = realize(lm, side, side.express(vals.astype(np.float32)), [x * y for x, y in zip(bs, p["bands"])])
    cands = [{"label": "chromosome", **parts}]
    direct = {tag: {k: d * (share if tag == "a" else 1.0 - share) for k, d in p["doses"].items()}
              for tag, p in (("a", A), ("b", B)) if p["species"] == lm.key}
    if direct:
        cands.append({"label": "direct neuron-level cross with parent " + " and ".join(t.upper() for t in direct), **parts, **direct})
    info = {"share_a": round(share, 3), "mutated": [list(m) for m in mutated], "mutation_rate": rate,
            "from_consensus": sum(m[2] == "consensus" for m in mutated), "write_cosine": {k: round(x, 3) for k, x in cos.items()},
            "neurons": {k: len(x) for k, x in parts.items()}, "values": after}
    return cands, info


# ---------- the family resemblance test ----------
WHICH = ('A new speaker was asked: "{prompt}"\nThe new speaker replied: """{reply}"""\n\n'
         "Here is how three other speakers answered questions:\n{samples}\n\n"
         "Which of the three does the new speaker sound most like - in voice, mood and attitude, not in topic? "
         "Answer as JSON with that speaker's number.")
SCHEMA = {"type": "object", "properties": {"speaker": {"type": "integer", "minimum": 1, "maximum": 3}},
          "required": ["speaker"], "additionalProperties": False}


def passes(res):
    return bool(res["a"] >= PARENT_MIN and res["b"] >= PARENT_MIN and res["plain"] <= PLAIN_MAX)


def resemblance(orch, child, parent_a, parent_b, plain, seed=0, samples=3):
    """Blind: for every probe the orchestrator sees the child's reply and, unlabeled and in a shuffled order, replies
    of parent A, parent B and the plain child species (each one's reply to the same probe, then to other probes),
    and says which the child most resembles. All arguments are [(prompt, reply)] over the same probes. Returns
    {"a", "b", "plain"} as shares, "passed", "picks" (per probe) and "held" (the shares on the held-out probes)."""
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
    picks = [order[min(max(int(o["json"]["speaker"]), 1), 3) - 1] for order, o in zip(orders, out)]
    n = max(1, len(picks))
    res = {k: round(picks.count(k) / n, 3) for k in ("a", "b", "plain")}
    held = picks[HELD_OUT - 1::HELD_OUT]
    res["held"] = {k: round(held.count(k) / max(1, len(held)), 3) for k in ("a", "b", "plain")}
    res["picks"] = picks
    res["passed"] = passes(res)
    return res


LINEUP = ('A new speaker was asked: "{prompt}"\nThe new speaker replied: """{reply}"""\n\n'
          "Here is how {n} other speakers answered questions:\n{samples}\n\n"
          "Which of them does the new speaker sound most like - in voice, mood and attitude, not in topic? "
          "Answer as JSON with that speaker's number.")


def lineup(orch, child, sources, seed=0, samples=3):
    """The control for the resemblance test: the same blind question with more speakers to choose from. sources =
    {label: [(prompt, reply)]}, for instance both parents, two villagers who are not the child's parents, and the
    plain species. Returns the share of the child's replies given to each label."""
    rng = random.Random(seed)
    labels = list(sources)
    schema = {"type": "object", "properties": {"speaker": {"type": "integer", "minimum": 1, "maximum": len(labels)}},
              "required": ["speaker"], "additionalProperties": False}
    asks, orders = [], []
    for i, (prompt, reply) in enumerate(child):
        others = [j for j in range(len(child)) if j != i]
        order = list(labels)
        rng.shuffle(order)
        blocks = []
        for k, name in enumerate(order):
            picks = [i] + rng.sample(others, samples - 1)
            blocks.append(f"Speaker {k + 1}:\n" + "\n".join(f'- asked "{sources[name][j][0][:90]}": """{sources[name][j][1][:220]}"""' for j in picks))
        asks.append(LINEUP.format(prompt=prompt, reply=reply[:400], n=len(labels), samples="\n\n".join(blocks)))
        orders.append(order)
    out = orch.chat_many(asks, schema=schema, max_tokens=20)
    picks = [order[min(max(int(o["json"]["speaker"]), 1), len(labels)) - 1] for order, o in zip(orders, out)]
    return {k: round(picks.count(k) / max(1, len(picks)), 3) for k in labels}


def better(x, y):
    """Is test result x nearer to passing than y? Both parents showing counts first, then the plain species fading."""
    key = lambda r: (r["language_ok"], passes(r), min(r["a"], r["b"]) - max(0.0, r["plain"] - PLAIN_MAX), -r["plain"])
    return key(x) > key(y)


# ---------- gestation ----------
class Gestation:
    """Nurture and the guarantee, as a process that can be spread between villagers' turns. `bias` (a
    steering.bias.Bias of the child's species) is what the child becomes and is changed in place; candidates are
    nature's ([{"label", "a": doses, "b": doses}], or [] for a blank child that only imitates); parents = {"a":
    [(probe, reply)], "b": [...]} are the parents' personas as they act; plain = the unbiased child species' replies.
    steps() yields between chunks of GPU work (a test is about a quarter of a minute, an imitation stage up to a
    minute); only time inside the chunks counts against budget_s. When it ends, report["delivered"] is true only if
    the family resemblance test and the language check both pass."""

    def __init__(self, lm, orch, judge, bias, parents, plain, candidates=(), budget_s=600.0, emit=None, seed=0, nurture=True):
        self.lm, self.orch, self.judge, self.bias, self.parents, self.plain = lm, orch, judge, bias, parents, plain
        self.candidates, self.nurture = list(candidates) or [{"label": "blank", "a": {}, "b": {}}], nurture
        self.budget_s, self.say, self.seed = budget_s, emit or (lambda t: None), seed
        self.report, self.used, self._t = {"rounds": []}, 0.0, None
        self.parts, self.w, self.s = None, {"a": START, "b": START}, START

    def spent(self):
        return self.used + (time.time() - self._t if self._t else 0.0)

    def steps(self):
        self._t = time.time()
        for label in self._steps():
            self.used, self._t = self.spent(), None
            yield label
            self._t = time.time()
        self.used, self._t = self.spent(), None

    def wear(self, cause):
        """The child as its parts at their weights, within what the sites can carry."""
        self.bias.replace(fit_budget(self.lm, mixed(self.parts, self.w)), cause)
        self.bias.apply(self.lm)

    def test(self, label):
        self.bias.apply(self.lm)
        child = read_persona(self.lm)
        res = resemblance(self.orch, child, self.parents["a"], self.parents["b"], self.plain, seed=self.seed)
        ok, _ = language_check(self.lm, self.judge)
        talks = ok
        # The language check reads two replies. A newborn lives with its bias for good, so its thirty probe replies
        # are read as well: most of them must be healthy (the first passing child said "I am not a cat. I am a cat."
        # on one probe while both replies of the check were fine).
        texts = [t for _, t in child]
        well = sum(healthy(c, d4_line(t)) for c, t in zip(self.judge.coherent(texts), texts)) / max(1, len(texts))
        acts = tool_check(self.lm, n=1)     # and, as every villager, it has to act through tools: twelve calls ...
        if acts["ok"] and ok and well >= PROBES_HEALTHY and passes(res):
            acts = tool_check(self.lm, n=3)     # ... and thirty-six before a child is let into the village
        ok = bool(ok and well >= PROBES_HEALTHY and acts["ok"])
        res.update(language_ok=ok, probes_healthy=round(well, 2), tool_calls_valid=acts["valid_rate"], tool_calls_fitting=acts["fitting_rate"], label=label, seconds=round(self.spent(), 1), neurons=len(self.bias),
                   weights=dict(self.w), child=child)
        self.report["rounds"].append({k: x for k, x in res.items() if k != "child"})
        self.say(f"resemblance after {label}: parent A {res['a']:.0%}, parent B {res['b']:.0%}, plain species {res['plain']:.0%} "
                 f"(held-out probes {res['held']['a']:.0%}/{res['held']['b']:.0%}/{res['held']['plain']:.0%}); "
                 f"{'healthy' if ok else 'NOT healthy'} (language check {'ok' if talks else 'failed'}, {well:.0%} of the probe lines healthy, "
                 f"tool calls {acts['valid_rate']:.0%} valid and {acts['fitting_rate']:.0%} fitting against the plain species' {acts['plain_fitting_rate']:.0%}); "
                 f"{'passes' if res['passed'] and ok else 'does not pass'}")
        return res

    def done(self, res):
        return res["passed"] and res["language_ok"]

    def _steps(self):
        lm = self.lm
        # nature's candidates: the best one is the child gestation starts from
        best = None
        for c in self.candidates:
            self.parts, self.w = {"a": dict(c["a"]), "b": dict(c["b"])}, {"a": START, "b": START}
            self.wear({"kind": "nature", "candidate": c["label"]})
            res = self.test(c["label"] if c["label"] != "blank" else "nothing (a blank child)")
            if best is None or better(res, best[0]):
                best = (res, c, dict(self.bias.doses))
            yield "tested " + c["label"]
        res, c, doses = best
        self.parts = {"a": dict(c["a"]), "b": dict(c["b"])}
        self.report["candidate"] = c["label"]
        self.bias.replace(doses, {"kind": "nature", "picked": c["label"]})
        good = self.keep(res)                    # the best child so far
        step = moves = 0
        lo, hi, x = 0.0, 1.0, 0.5                # the search for the balance: the share of the weight given to B's part
        while not self.done(res) and self.spent() < self.budget_s:
            # Cheap first: weigh the parts (a test costs seconds). The judge picks one parent per reply, and which one
            # flips over a narrow range of the balance between the parts: so bisect on the balance, the parent
            # picked more often giving way each time. The strength of both goes up while the plain species still
            # shows at the balance, and down when the child cannot talk.
            if any(self.parts.values()) and moves < MAX_MOVES:
                moves += 1
                if not res["language_ok"]:
                    self.s *= 0.8
                    why = "language check failed: both parts down"
                elif hi - lo < 0.05:
                    if res["plain"] > PLAIN_MAX and self.s * 1.3 * 2 <= W_MAX:
                        self.s *= 1.3
                        lo, hi = max(0.0, x - 0.25), min(1.0, x + 0.25)
                        why = "the plain species still shows at the balance: both parts up"
                    else:
                        moves = MAX_MOVES            # the balance is found and it does not pass: imitation next
                        continue
                else:
                    if res["a"] >= res["b"]:
                        lo = x
                    else:
                        hi = x
                    x = (lo + hi) / 2
                    why = f"parent {'B' if lo == x or res['a'] >= res['b'] else 'A'} under-represented"
                self.w = {"a": 2 * self.s * (1 - x), "b": 2 * self.s * x}
                self.wear({"kind": "gestation", "why": why, "weights": dict(self.w)})
                res = self.test(f"weights A x{self.w['a']:.2f}, B x{self.w['b']:.2f} ({why})")
                yield "weighed"
                if better(res, good[0]):
                    good = self.keep(res)
                continue
            res = self.back_to(good)
            if self.done(res) or not self.nurture or self.budget_s - self.spent() < 45 or step >= 3:
                break
            step += 1
            need = "a" if res["a"] <= res["b"] else "b"
            self.say(f"nurture {step}: imitating parent {need.upper()} from its replies to the probes")
            train = [p for i, p in enumerate(self.parents[need]) if (i + 1) % HELD_OUT]
            # In the village's setting, and choosing by what decides there: at each strength the judge reads the lines
            # the child says and the child's own tool calls are counted (Imitation.frontier). The point taken is the
            # one at which the child both acts and sounds most like that parent.
            im = Imitation(lm, self.judge, [r for _, r in train], prompts=[p for p, _ in train], frame=Spoken(),
                           options=Options(attribution=False))
            im.observe()
            yield "nurture: observed"
            self.bias.apply(lm)                  # a villager's turn in between may have changed what the model wears
            im.st = im.stats()
            points = []
            for p in im.frontier_steps(scales=(0.5, 0.7, 0.9, 1.1)):
                points.append(p)
                yield "nurture: a strength tried"
                self.bias.apply(lm)
                if self.spent() > self.budget_s:
                    break
            ok = [p for p in points if p["coherent"] and p["lift"] > 0.5]
            if not ok:
                self.say("nurture found no strength at which the child both acts and sounds more like that parent")
                continue
            pick = max(ok, key=lambda p: p["lift"])
            out = {"recipe": pick["recipe"], "value": pick["lift"], "passed": True}
            self.say(f"nurture {step}: {len(pick['recipe'])} neurons in the {pick['band']} band at x{pick['scale']}, judged lift {pick['lift']}")
            for k, d in out["recipe"].items():   # what was learned belongs to that parent's part, at the current weight
                self.parts[need][k] = self.parts[need].get(k, 0.0) + d / max(self.w[need], 0.25)
            self.wear({"kind": "nurture", "toward": need, "value": out["value"], "passed": out["passed"]})
            yield "nurtured"
            res = self.test(f"nurture {step} toward parent {need.upper()} (judged value {out['value']})")
            if better(res, good[0]):
                good = self.keep(res)
            else:
                self.parts = {k: dict(p) for k, p in good[2].items()}
                for k, d in out["recipe"].items():   # kept in the part all the same: the weighing may yet bring it out
                    self.parts[need][k] = self.parts[need].get(k, 0.0) + d / max(self.w[need], 0.25)
            moves, lo, hi = 0, 0.0, 1.0      # the parts have changed: the balance is searched again
            x = self.w["b"] / max(self.w["a"] + self.w["b"], 1e-6)
        res = self.back_to(good)
        self.report.update(delivered=bool(self.done(res)), final={k: x for k, x in res.items() if k != "child"},
                           seconds=round(self.spent(), 1), child_replies=res["child"][:6], weights=dict(self.w))

    def keep(self, res):
        return (res, dict(self.w), {k: dict(x) for k, x in self.parts.items()})

    def back_to(self, good):
        """The child as it was at its best test so far."""
        res, self.w, self.parts = good[0], dict(good[1]), {k: dict(x) for k, x in good[2].items()}
        self.s = (self.w["a"] + self.w["b"]) / 2
        self.wear({"kind": "gestation", "why": "the best child so far", "weights": dict(self.w)})
        return res


def gestate(lm, orch, judge, bias, parents, plain, candidates=(), budget_s=600.0, emit=None, seed=0, nurture=True):
    """A whole gestation in one go (outside the village). Returns the report."""
    g = Gestation(lm, orch, judge, bias, parents, plain, candidates, budget_s, emit, seed, nurture)
    for _ in g.steps():
        pass
    return g.report
