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
from ..steering.health import d4, healthy
from ..steering.imitate import Imitation, Options
from ..steering.trials import rounded
from .probes import PROBES, read_persona

PARENT_MIN, PLAIN_MAX = 0.25, 0.40
PER_SITE_NEURONS, CANDIDATES, DOSE_CAP = 16, 96, 0.35
LANGUAGE_PROMPTS = ["Tell me about your day.", "What should we do this afternoon?"]   # section 6's two fixed prompts


# ---------- language ----------
def language_check(lm, judge, tokens=48):
    """Section 6's check: two fixed neutral prompts, short free-running replies, the loop check and the judge's
    coherence. Returns (ok, [{text, coherent, d4}])."""
    texts = [g["text"] for g in lm.generate([[{"role": "user", "content": p}] for p in LANGUAGE_PROMPTS], max_new=tokens, batch=2)]
    coh = judge.coherent(texts)
    rows = [{"text": t, "coherent": c, "d4": round(d4(t), 2)} for t, c in zip(texts, coh)]
    return all(healthy(r["coherent"], r["d4"]) for r in rows), rows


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
def nurture_step(lm, judge, parent_replies, emit=None, budget_s=300.0):
    """One imitation step toward a parent's real replies to the probes, on top of the child's current bias. Returns
    the Imitation result (its recipe is to be added to the child's bias)."""
    prompts = [p for p, _ in parent_replies]
    targets = [r for _, r in parent_replies]
    opts = Options(budget_s=budget_s, rounds=1, prune=False)
    return Imitation(lm, judge, targets, prompts=prompts, options=opts, emit=emit).run()


def gestate(lm, orch, judge, bias, parents, plain, budget_s=600.0, emit=None, seed=0):
    """Nurture and the guarantee. `bias` (a steering.bias.Bias of the child's species) holds whatever nature gave the
    child and is changed in place; parents = {"a": [(probe, reply)], "b": [...]} are the parents' personas as they
    act; plain = the unbiased child species' replies. Up to budget_s of GPU time. Returns the report, with
    "delivered" true only if the family resemblance test and the language check both pass."""
    say = emit or (lambda t: None)
    t0, report = time.time(), {"rounds": []}

    def test(label):
        bias.apply(lm)
        child = read_persona(lm)
        res = resemblance(orch, child, parents["a"], parents["b"], plain, seed=seed)
        ok, lang = language_check(lm, judge)
        res.update(language_ok=ok, label=label, seconds=round(time.time() - t0, 1), neurons=len(bias))
        report["rounds"].append(res)
        say(f"resemblance after {label}: parent A {res['a']:.0%}, parent B {res['b']:.0%}, plain species {res['plain']:.0%}; "
            f"language {'ok' if ok else 'BROKEN'}; {'passes' if res['passed'] and ok else 'does not pass'}")
        return res, child, ok

    res, child, ok = test("nature")
    step = 0
    while not (res["passed"] and ok) and time.time() - t0 < budget_s:
        if not ok:   # a child that cannot talk: back off before anything else
            bias.scale(0.7, {"kind": "gestation", "why": "language check failed"})
            res, child, ok = test("backing off x0.7")
            if not ok and len(report["rounds"]) > 6:
                break
            continue
        step += 1
        need = "a" if res["a"] <= res["b"] else "b"
        say(f"nurture {step}: imitating parent {need.upper()} from its replies to the probes")
        before = dict(bias.doses)
        bias.apply(lm)
        out = nurture_step(lm, judge, parents[need], emit=None, budget_s=min(300.0, max(60.0, budget_s - (time.time() - t0))))
        if not out["recipe"]:
            say("nurture found no recipe")
            break
        bias.add(out["recipe"], {"kind": "nurture", "toward": need, "value": out["value"], "passed": out["passed"]})
        bias.doses = fit_budget(lm, bias.doses)
        res, child, ok = test(f"nurture {step} toward parent {need.upper()} (judged value {out['value']})")
        if not ok:
            bias.replace(before, {"kind": "rollback", "why": "nurture broke the child's language"})
            res, child, ok = test("rollback")
            break
    report.update(delivered=bool(res["passed"] and ok), final=res, seconds=round(time.time() - t0, 1),
                  child_replies=child[:6])
    return report
