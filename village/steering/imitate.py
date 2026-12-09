"""Imitation by contrast (section 4b, addendum part B): move a learner's neurons so that it acts more like a set of
target replies. The one primitive behind founders, gestation and experience. A port of the Explorer's persona method
(brain_persona.py) in which the persona is given as text to resemble instead of a system prompt to obey, so the
targets can come from the orchestrator, from another villager or from another species: any model can read any text.

  1. observe   the learner answers the prompts itself; then the target replies are run through it as if they were
               its own turns. Mean activation of every neuron and mean residual of every site over each reply.
  2. score     on the score pairs, per site in the band: v = mean target residual - mean own residual. A neuron is a
               candidate when it fires differently on the targets (paired |t| >= 3) and its natural push points
               along v (carry > 0); its push sign is the sign that writes along v. Rankings: carry, |cos|, and a
               gradient attribution of the paper score that is checked against real forward passes on every run.
  3. recipe    the top K candidates (8, 16, 24, 32) at doses proportional to |cos|, each capped, scaled to a summed
               push along v of 1.4 to 4 persona displacements. Many small pushes; never more than 32 neurons.
  4. tiers     paper score (no generation: does the push make the target replies' openings more likely, and more
               than the learner's own?), rollout (free-running replies: loop check, naturalness), judge (the
               orchestrator reads free-running replies; a 256-token reply must stay healthy). Each tier is passed
               before the next is paid for, and only the judge accepts.
  5. tune      one scale for the whole recipe, by the judge; neurons whose removal costs nothing are pruned.
  6. improve   while time is left and the recipe is not verified: one change chosen from how it failed.

Steering is by neurons only. A row that carries a push never carries a system prompt, and never any text in
`banned` (a founder's seed exists as text only offline, on the judge's side).

What differs from the Explorer, and why:
  - No teacher distribution: the targets are text, so tier 1 is the likelihood score (the Explorer's fallback path).
    It reads only the first OPEN tokens of each reply, because the Explorer measured that the opening decides a
    free-running reply and that later positions only measure how much a push disturbs the text.
  - Tier 2 has no "persona score" (that needed the system-prompted model): it checks loops and naturalness, and
    the survivors go to the judge in the order of their paper score.
  - The attribution gradient is taken at the down projection's output and turned into per-neuron numbers by the
    chain rule (LM.grad_lp), instead of an offset per neuron on its input: the same quantity, one small tensor.
"""
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .bias import PER_SITE, SITE_NORMED
from .frame import HOLDOUT, LONG_PROMPT, LONG_TOKENS, OBS, TRAIN, Chat  # noqa: F401  (the prompt sets live with the frame)
from .health import COHERENT_MIN, D4_MIN, d4
from .trials import Trials, rounded, scaled


@dataclass
class Options:
    tokens: int = 64            # reply tokens observed and rolled out
    open: int = 12              # reply tokens the paper score reads
    per_site: int = 6           # candidates per site and ranking
    max_neurons: int = 32       # never more per step
    max_total: int = 96         # a persona may be built in up to three steps (each a batch found against the learner
                                # as steered so far). Measured need: on Bolt and WePocket one step of 32 stayed "subtle"
                                # (judged value 0.8 and 2.7) and scaling its doses broke language before the manner
                                # showed, so what is missing has to come from more neurons at more sites, not larger doses
    dose_cap: float = 0.35      # every dose of a built recipe stays under this ...
    tune_cap: float = 0.5       # ... and under this after the scale is tuned
    grid_k: tuple = (8, 16, 24, 32)
    targets: tuple = (1.4, 2.0, 2.8, 4.0)    # summed push along v, in persona displacements
    t2_k: int = 7               # recipes sent to the rollout check
    t3_k: int = 3               # survivors sent to the judge
    nat_floor: float = 1.3      # nats per token a rollout may lose against the untouched rollouts (the Explorer's)
    budget_s: float = 600.0
    keep_floor: float = 0.3     # nats a recipe may take from the likelihood of the learner's own actions (the opening
                                # of its call, summed; the worst third of the frame's keep rows). In the village a push
                                # found on spoken lines otherwise changes what the villager does: the first founder
                                # made there said its lines at a judged 8 and chose a fitting tool in 21% of the
                                # situations instead of 81%. Per token the loss looks harmless (0.1 to 0.3 nats); the
                                # tool is decided in one or two tokens, so it is the sum that counts
    harm_max: float = 0.5       # a neuron predicted to cost the own actions more than this per unit of dose is not used
    grad_free_gb: float = 16.0  # free memory a backward pass over a world-card row needs; in the running village, with six
                                # models and the orchestrator loaded, there is about half of that, and the balancing is skipped
    attr_pairs: int = 0         # score pairs the attribution check runs on (0 = half of them); fewer where rows are long
    attribution: bool = True
    prune: bool = True
    rounds: int = 3             # improvement rounds at most


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return 0.0
    ra, rb = a.argsort().argsort().astype(float), b.argsort().argsort().astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


class Imitation:
    def __init__(self, lm, judge, targets, prompts=None, wish=None, banned=(), options=None, emit=None, frame=None):
        """targets[i] is the reply to resemble for prompts[i]. wish: a description of the manner for the judge (a
        founder's seed, offline only); without it the judge compares with sample target replies (rule 2). frame:
        the setting (steering.frame): a chat question and a free reply, or the village's spoken line."""
        self.frame = frame or Chat()
        prompts = self.frame.obs if prompts is None else prompts
        assert len(prompts) == len(targets) and len(prompts) >= 24, "at least 24 prompt / target pairs"
        self.lm, self.judge, self.o = lm, judge, options or Options()
        self.prompts, self.targets, self.banned = list(prompts), list(targets), tuple(banned)
        n = len(prompts)
        a = round(2 * n / 3)
        b = a + (n - a + 1) // 2
        self.score, self.select, self.rollout = list(range(a)), list(range(a, b)), list(range(b, n))
        self.wish = wish if wish else [self.targets[i] for i in self.select[:5]]
        self.train, self.holdout = list(self.frame.train), list(self.frame.holdout)
        self.trials = Trials(lm, judge, prompts=self.train + self.holdout + ([self.frame.long[0]] if self.frame.long else []),
                             banned=banned, frame=self.frame)
        self.log, self._emit, self.t0, self.paused, self.done = [], emit, time.time(), 0.0, None
        self.pool = {}      # judged recipes by key: {recipe, value, sides, passed, move}
        self.lo, self.hi = 2, lm.S - 5   # the band, inclusive: the first sites act on raw tokens, the last write tokens

    # ---------- small helpers ----------
    def say(self, text):
        self.log.append(f"{time.time() - self.t0:6.1f}s  {text}")
        if self._emit:
            self._emit(text)

    def left(self):
        return self.o.budget_s - (time.time() - self.t0 - self.paused)

    @staticmethod
    def key(recipe):
        return tuple(sorted(rounded(recipe).items()))

    def fit(self, recipe):
        """A recipe kept inside what a site can carry: where its push at a site exceeds the ceiling (tighter where a
        norm follows the MLP, see steering.bias), that site's doses are scaled down."""
        size = self.lm.push_size(recipe)
        out = dict(recipe)
        for s, x in enumerate(size):
            cap = SITE_NORMED if self.lm.sites[s].post is not None else PER_SITE
            if x > cap:
                for k in [k for k in out if k[0] == s]:
                    out[k] *= cap / x
        return rounded(out)

    # ---------- 1. observe ----------
    def observe(self, extra=None):
        """Own replies and target replies through the learner, with `extra` (a recipe) pushed when given: the second
        batch of neurons is found against the learner as steered so far."""
        lm, o = self.lm, self.o
        rows = [self.frame.row(lm, p) for p in self.prompts]
        push = [extra] * len(rows) if extra else None
        b = 32 if self.grad_batch(rows) > 1 else 12        # rows per pass: fewer where each carries the whole world card
        torch.cuda.empty_cache()
        own = lm.generate(rows, max_new=o.tokens, pushes=push, batch=b)
        stop = min(lm.stop_ids)
        own_ids = [g["ids"] or [stop] for g in own]
        tgt_ids = [self.frame.target_ids(lm, t, limit=o.tokens) for t in self.targets]
        fo = lm.forced(list(zip(rows, own_ids)), capture=True, pushes=push, batch=min(b, 16))
        ft = lm.forced(list(zip(rows, tgt_ids)), capture=True, pushes=push, batch=min(b, 16))
        ob = {"rows": rows, "own_ids": own_ids, "tgt_ids": tgt_ids, "own_text": [self.frame.said(lm, g) for g in own],
              "acts_o": torch.stack(fo["acts"]), "acts_t": torch.stack(ft["acts"]),
              "resid_o": torch.stack(fo["resid"]), "resid_t": torch.stack(ft["resid"]),
              "lp_o": fo["lp"], "lp_t": ft["lp"]}
        if not extra:
            self.ob = ob
        return ob

    # ---------- 2. score every neuron ----------
    def stats(self, ob=None):
        """Per-neuron statistics over the score pairs: v [S, H] and its norms, the mean paired activation difference
        d and its t statistic, cos between each neuron's write direction and v, carry (the neuron's natural push
        along v in dose units) and, when attribution is on, attr (the predicted change of the paper score per unit
        of dose)."""
        lm, ob = self.lm, ob or self.ob
        sc = torch.tensor(self.score, device=lm.dev)
        with torch.inference_mode():
            D = ob["acts_t"][sc] - ob["acts_o"][sc]
            P = D.shape[0]
            d = D.mean(0)
            t = d / (D.std(0) / math.sqrt(P) + 1e-6)
            v = (ob["resid_t"][sc] - ob["resid_o"][sc]).mean(0)
            vn = v.norm(dim=-1)
        G = None
        if self.o.attribution:
            try:
                rows = [(ob["rows"][i], ob["tgt_ids"][i]) for i in self.score] + [(ob["rows"][i], ob["own_ids"][i]) for i in self.score]
                w = [1.0 / P] * P + [-1.0 / P] * P
                torch.cuda.empty_cache()
                G = lm.grad_lp(rows, w, opening=self.o.open, batch=self.grad_batch(ob["rows"]))
            except torch.OutOfMemoryError:
                self.say("attribution: out of memory in the backward pass, ranking without it")
                torch.cuda.empty_cache()
        Gk, krows = None, self.keep_rows()
        if krows and ob is self.ob:
            # The same attribution for what must stay: the likelihood of the learner's own action, row by row. One
            # backward pass over one world-card row peaks at 17 GB on WePocket (3 GB for the forward pass): what the
            # forward passes before it left cached is given back first, or the pass spills into shared memory.
            torch.cuda.empty_cache()
            free = torch.cuda.mem_get_info()[0] / 2 ** 30 if torch.cuda.is_available() else 0.0
            if free < self.o.grad_free_gb and self.grad_batch(ob["rows"]) == 1:
                self.say(f"{free:.0f} GB of the card free: the recipes are not balanced against the learner's own actions "
                         "(the check on acting still decides)")
            else:
                try:
                    Gk = torch.stack([lm.grad_lp([r], [1.0], batch=1) for r in krows])        # [R, S, hidden]
                except torch.OutOfMemoryError:
                    pass
            torch.cuda.empty_cache()
        cos, carry = torch.zeros_like(d), torch.zeros_like(d)
        attr = torch.zeros_like(d) if G is not None else None
        harm = torch.zeros(d.shape[0], d.shape[1], Gk.shape[0], device=d.device) if Gk is not None else None
        with torch.inference_mode():
            for s in range(self.lo, self.hi + 1):
                W = lm.write_dirs(s)                                  # [N, H]: what each neuron writes to the residual
                proj = W @ (v[s] / (vn[s] + 1e-9))                    # ||w|| * cos
                cos[s] = proj / lm.write_norm[s].clamp(min=1e-8)
                carry[s] = d[s] * proj / lm.resid_p50[s]
                if attr is not None or harm is not None:
                    raw = W / lm.gain[s]                              # the down column as added to the MLP output
                if attr is not None:
                    attr[s] = (raw @ G[s]) * lm.unit[s]               # d(paper score) / d(dose), by the chain rule
                if harm is not None:      # [N, R]: nats per token each own action loses per unit of this neuron's dose
                    harm[s] = -(raw @ Gk[:, s].T) * lm.unit[s][:, None]
                del W
            keep = torch.zeros(d.shape[0], dtype=torch.bool, device=d.device)
            keep[self.lo:self.hi + 1] = True
            d, t = d * keep[:, None], t * keep[:, None]
        if harm is None and getattr(self, "st", None) is not None and ob is not self.ob:
            harm = self.st.get("harm")                              # a later step reuses the first step's prediction
        return {"v": v, "vn": vn, "d": d, "t": t, "cos": cos, "carry": carry, "attr": attr, "harm": harm}

    def candidates(self, st, ranking, per_site=None, band=None):
        """The gated neurons under one ranking, at most per_site per site, best first."""
        lo, hi = band or (self.lo, self.hi)
        with torch.inference_mode():
            gate = (st["carry"] > 0) & (st["t"].abs() >= 3)
            sign = torch.sign(st["cos"])
            if st.get("harm") is not None:      # pushed its way, the neuron must not be predicted to change what the learner does
                gate = gate & ((st["harm"].mean(-1) * sign).abs() <= self.o.harm_max)
            score = {"attr": lambda: st["attr"] * sign, "cos": lambda: st["cos"].abs(), "carry": lambda: st["carry"]}[ranking]()
            score = torch.where(gate & (score > 0), score, torch.zeros_like(score))
            k = min(int(per_site or self.o.per_site), score.shape[1])
            vals, idx = score[lo:hi + 1].topk(k, dim=1)
            vals, idx, cos, carry = vals.cpu().numpy(), idx.cpu().numpy(), st["cos"].cpu().numpy(), st["carry"].cpu().numpy()
        out = []
        for i, s in enumerate(range(lo, hi + 1)):
            for val, n in zip(vals[i], idx[i]):
                if val > 0:
                    out.append({"site": int(s), "n": int(n), "sign": 1 if cos[s, n] > 0 else -1, "cos": float(cos[s, n]),
                                "carry": float(carry[s, n]), "score": float(val),
                                "w": float(val) if ranking == "attr" else abs(float(cos[s, n]))})
        out.sort(key=lambda c: -c["score"])
        return out

    def attr_check(self, st):
        """The attribution ranking against reality: its top 50 neurons and 50 random gated ones are each pushed alone
        at dose 0.1 with real forward passes and the measured change of the paper score is compared with the
        predicted one. Returns the rank correlation; under 0.5 the ranking is dropped."""
        top = self.candidates(st, "attr", per_site=50)[:50]
        with torch.inference_mode():
            gate = ((st["carry"] > 0) & (st["t"].abs() >= 3)).nonzero().cpu().numpy()
            cos = st["cos"].cpu().numpy()
        rng = np.random.default_rng(0)
        pick = gate[rng.choice(len(gate), min(50, len(gate)), replace=False)] if len(gate) else []
        test = [(c["site"], c["n"], c["sign"]) for c in top] + [(int(s), int(n), 1 if cos[s, n] > 0 else -1) for s, n in pick]
        if len(test) < 10:
            return 0.0
        half = self.score[:self.o.attr_pairs or max(4, len(self.score) // 2)]
        meas = self.paper([{(s, n): 0.1 * sg} for s, n, sg in test], pairs=half)
        pred = [0.1 * sg * float(st["attr"][s, n]) for s, n, sg in test]
        rho = spearman(pred, meas)
        self.say(f"attribution check: {len(test)} single pushes, predicted against measured rank correlation {rho:+.2f} "
                 f"(top 50 measured {np.mean(meas[:len(top)]):+.3f} nats, random {np.mean(meas[len(top):]):+.3f})")
        return rho

    # ---------- 3. recipes ----------
    def along(self, st, site, cos):
        """How far one unit of dose moves the residual along v, as a share of the persona's own displacement there."""
        return abs(cos) * self.lm.resid_p50[site] / max(float(st["vn"][site]), 1e-6)

    def along_total(self, st, recipe):
        return float(sum(abs(d) * self.along(st, s, float(st["cos"][s, n])) for (s, n), d in recipe.items()))

    def recipe(self, st, cands, K, target, cap=None):
        """The first K candidates at doses proportional to their weight, each capped, scaled so that the summed push
        along v hits the target (persona displacements); when every dose is at the cap the target is not reached."""
        cap = cap or self.o.dose_cap
        top = cands[:min(K, self.o.max_neurons)]
        if not top:
            return {}
        w = np.array([max(c["w"], 1e-9) for c in top])
        a = np.array([self.along(st, c["site"], c["cos"]) for c in top])
        w = w / w.max()
        total = lambda s: float((np.minimum(cap, s * w) * a).sum())
        lo, hi = 0.0, cap / w.min()
        if total(hi) > target:
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if total(mid) < target else (lo, mid)
        x = np.minimum(cap, hi * w)
        return self.fit(self.balance(st, {(c["site"], c["n"]): float(c["sign"] * dose) for c, dose in zip(top, x)}))

    def balance(self, st, recipe):
        """The recipe with its predicted effect on the learner's own actions taken out: the doses are projected onto
        what leaves every keep row's likelihood unchanged to first order (many small pushes whose side effects on
        what the villager does cancel), signs locked and nothing grown past the cap. Unchanged in a setting with
        nothing to keep."""
        if st.get("harm") is None or len(recipe) < 4:
            return recipe
        keys = list(recipe)
        d0 = np.array([recipe[k] for k in keys])
        H = torch.stack([st["harm"][s, n] for s, n in keys], 1).double().cpu().numpy()      # [R, neurons]
        A = H @ H.T
        d = d0 - H.T @ np.linalg.solve(A + 1e-3 * np.trace(A) / len(A) * np.eye(len(A)), H @ d0)
        d = np.where(np.sign(d) == np.sign(d0), d, 0.0)
        d = np.clip(d, -np.abs(d0).max(), np.abs(d0).max())
        return {k: float(x) for k, x in zip(keys, d) if abs(x) >= 0.002}

    def grid(self, st, ranking):
        cands = self.candidates(st, ranking)
        out = []
        for K in self.o.grid_k:
            for tg in self.o.targets:
                r = self.recipe(st, cands, K, tg)
                if r and r not in [x for x, _ in out]:
                    out.append((r, f"{ranking} K{K} push {tg}"))
        return out

    # ---------- 4. the tiers ----------
    def paper(self, recipes, pairs=None, ob=None):
        """Tier 1, the paper score (no generation), per recipe: over the openings of the pairs, how much more likely
        the target reply becomes, and not less than it gains on the learner's own reply: mean of min(dt, dt - do)."""
        lm, ob, o = self.lm, ob or self.ob, self.o
        pairs = self.select if pairs is None else pairs
        rows_t = [(ob["rows"][i], ob["tgt_ids"][i][:o.open]) for i in pairs]
        rows_o = [(ob["rows"][i], ob["own_ids"][i][:o.open]) for i in pairs]
        m = len(pairs)
        base = lm.forced(rows_t + rows_o, batch=64)["lp"]
        bt, bo = np.array(base[:m]), np.array(base[m:])
        out = []
        for lo in range(0, len(recipes), 16):   # sixteen recipes' rows per call
            part = recipes[lo:lo + 16]
            f = lm.forced((rows_t + rows_o) * len(part), pushes=[r for r in part for _ in range(2 * m)], batch=64)["lp"]
            for j in range(len(part)):
                lp = np.array(f[j * 2 * m:(j + 1) * 2 * m])
                dt, do = lp[:m] - bt, lp[m:] - bo
                out.append(float(np.minimum(dt, dt - do).mean()))
        return out

    def frontier(self, st=None, scales=(0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.1, 1.4, 1.8, 2.4), K=32, target=2.0):
        return list(self.frontier_steps(st, scales, K, target))

    def frontier_steps(self, st=None, scales=(0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.1, 1.4, 1.8, 2.4), K=32, target=2.0):
        """For a setting in which a manner costs something else (the village: what is said against what is done). The
        same statistics give one balanced recipe per depth band (the lower half of the usable sites, and all of them);
        each is walked up in scale, and at every point the judge reads the lines (style, health) and the frame says
        whether the learner still works there (frame.works: acting through tools). A band stops after two points in
        a row that are not coherent, or once more scale no longer brings more of the manner. Ten scales: a point
        costs about twenty seconds with world-card rows. The range is wide because species differ: on WePocket a line already breaks
        at x0.4 of the same kind of recipe that Gemma, whose sites carry less per dose, takes at x2.5 without showing much. The points: {"band", "scale", "recipe", "style", "lift", "healthy", "works",
        "coherent", "detail", "said"}; frontier_steps yields them one at a time (a gestation runs between turns).

        Measured on Ministral with a grumbler's lines as targets (bench/founders/tradeoff_Gruff.json): balanced, lower
        half, x0.75: style 3.3 with 89% fitting calls (the plain species: 81%), x1.0: style 5.5 with 25%. All sites,
        not balanced, x0.75: style 4.8 with 56%. The upper third: calls stop being valid before the manner shows."""
        st = st or self.st
        S = self.lm.S
        for label, band in (("lower half", (self.lo, S // 2 - 1)), ("all", (self.lo, self.hi))):
            base = self.recipe(st, self.candidates(st, "carry", band=band), K, target)
            fails, seen = 0, []
            for sc in (scales if base else ()):
                p = self.point(label, sc, scaled(base, sc, 1.0))
                yield p
                seen.append(p["style"])
                fails = 0 if p["coherent"] else fails + 1
                if fails >= 2:
                    break
                if sc >= 1.0 and len(seen) >= 4 and max(seen[-3:]) < max(seen[:-3]) + 0.3:
                    break      # three more steps of scale and no more of the manner: the sites are saturated (Gemma)

    def point(self, label, sc, r):
        """One point of the frontier: recipe r judged on the lines and checked for whether the learner still works."""
        prompts = self.train + self.holdout
        self.trials.fill([(r, p, self.trials.tokens) for p in prompts])
        sides = [self.trials.measure(self.wish, r, p)["up"] for p in prompts]
        well = all(x["healthy"] for x in sides)
        works, detail = self.frame.works(self.lm, r) if well else (False, {})
        p = {"band": label, "scale": sc, "recipe": r, "style": round(sum(x["style"] for x in sides) / len(sides), 2),
             "lift": round(sum(x["lift"] for x in sides) / len(sides), 2), "healthy": well, "works": bool(works),
             "coherent": bool(well and works), "detail": {k: v for k, v in detail.items() if k in ("valid_rate", "fitting_rate", "plain_fitting_rate")},
             "said": [x["text"] for x in sides], "untouched": round(sum(x["zero_style"] for x in sides) / len(sides), 2)}
        acts = (f"acts: {p['detail'].get('valid_rate')} valid, {p['detail'].get('fitting_rate')} fitting{'' if works else ' (NOT enough)'}"
                if well else "a line broke")
        p["push"] = round(sum(self.lm.push_size(r)), 3)
        self.say(f"{label} x{sc}: {len(r)} neurons, push {p['push']}, style {p['style']}, {acts} | {ascii(max(p['said'], key=len)[:80])}")
        return p

    def further(self, have, label="a further step", scales=(0.5, 0.75, 1.0, 1.3, 1.7, 2.2)):
        """One more step on top of a recipe: again at most max_neurons neurons, found against the learner as steered
        so far (the targets against what it says with `have` on), balanced, and walked up in scale with `have` kept
        as it is. For species on which one step shows little whatever its scale: on Bolt a worrier's lines stayed
        under a judged 1.5 from x0.4 to x2.5 of one step. Yields points like frontier_steps."""
        if len(have) + 8 > self.o.max_total:
            return
        st2 = self.stats(self.observe(extra=have))
        more = [c for c in self.candidates(st2, "carry") if (c["site"], c["n"]) not in have]
        add = self.recipe(st2, more, min(self.o.max_neurons, self.o.max_total - len(have)), 2.0)
        fails = 0
        for sc in (scales if add else ()):
            p = self.point(label, sc, self.fit({**have, **scaled(add, sc, 1.0)}))
            yield p
            fails = 0 if p["coherent"] else fails + 1
            if fails >= 2:
                break

    def grow(self, recipe, factor=1.12, steps=6, damp=0.6):
        """The recipe made stronger while what the learner does is held in place: a continuation. At each step the
        effect of every pushed neuron on the likelihood of each of the learner's own actions is measured where the
        recipe stands now (one backward pass per keep row with the recipe on), the growth is projected onto what
        leaves those likelihoods unchanged, and what they have already lost is partly taken back. First-order
        balancing at zero (balance) holds only so far: on Ministral a balanced recipe kept 89% fitting calls at
        x0.75 and 25% at x1.0. Yields each step's recipe (signs locked, doses capped at tune_cap).

        Kept as a measurement, not used for founders: tried on the same recipe it held the actions perfectly (78 to
        86% fitting over eight steps) and the manner went with them (judged style 1.4 at most). In this model the
        grumbler's manner and what it does differently are partly one direction."""
        lm, rows = self.lm, self.keep_rows()
        if not rows:
            return
        keys = list(recipe)
        d = np.array([recipe[k] for k in keys], float)
        sign = np.sign(d)
        sites = sorted({s for s, _ in keys})
        with torch.inference_mode():       # each pushed neuron's write column, as added to the MLP output, times its unit
            col = {}
            for s in sites:
                W = lm.write_dirs(s)
                for (s2, n) in keys:
                    if s2 == s:
                        col[(s2, n)] = (W[n] / lm.gain[s]) * lm.unit[s][n]
                del W
        for _ in range(steps):
            now = {k: float(x) for k, x in zip(keys, d) if x}
            G = torch.stack([lm.grad_lp([r], [1.0], pushes=now, batch=1) for r in rows])            # [R, S, hidden]
            H = -torch.stack([torch.stack([G[r, s] @ col[(s, n)] for (s, n) in keys]) for r in range(len(rows))]).double().cpu().numpy()
            lost = self._keep_base / self._keep_len - np.array(lm.forced(rows, pushes=[now] * len(rows), batch=48)["lp"])   # nats per token, per row
            A = H @ H.T
            inv = np.linalg.inv(A + 1e-3 * np.trace(A) / len(A) * np.eye(len(A)))
            step = (factor - 1.0) * d
            step = step - H.T @ (inv @ (H @ step))                    # grow only where the actions do not move
            back = -H.T @ (inv @ np.maximum(lost, 0.0))               # and take back what they have lost so far
            d = d + step + damp * back
            d = np.where(np.sign(d) == sign, d, 0.0)
            d = np.clip(d, -self.o.tune_cap, self.o.tune_cap)
            yield self.fit({k: float(x) for k, x in zip(keys, d) if abs(x) >= 0.002})

    def grad_batch(self, rows):
        """Rows per backward pass: four where prompts are a line of chat; one where each carries the whole world card
        (measured on a 32 GB card: four such rows keep about 20 GB of activations for the backward pass, which with
        the orchestrator loaded spills into shared memory and takes minutes instead of seconds)."""
        return 4 if max(len(self.lm.ids_of(r)) for r in rows) < 300 else 1

    def keep_rows(self):
        """What the push must leave alone in this setting (frame.keep), read once, with the learner as it is now."""
        if not hasattr(self, "_keep"):
            self._keep = self.frame.keep(self.lm)
            self._keep_len = np.array([len(r) for _, r in self._keep], float)
            self._keep_base = np.array(self.lm.forced(self._keep, batch=48)["lp"]) * self._keep_len if self._keep else None
        return self._keep

    def keeps(self, recipes):
        """Per recipe: the change in the log-probability of the learner's own actions (the opening of each call,
        summed over its tokens), over the worst third of the keep rows. 0 = untouched; -0.7 = half as likely."""
        rows = self.keep_rows()
        if not rows:
            return [0.0] * len(recipes)
        n, out = len(rows), []
        for lo in range(0, len(recipes), 8):
            part = recipes[lo:lo + 8]
            f = self.lm.forced(rows * len(part), pushes=[r for r in part for _ in range(n)], batch=48)["lp"]
            for j in range(len(part)):
                delta = np.sort(np.array(f[j * n:(j + 1) * n]) * self._keep_len - self._keep_base)
                out.append(float(delta[:max(1, n // 3)].mean()))
        return out

    def rollouts(self, recipes, ob=None):
        """Tier 2, the rollout check (free-running, no judge): replies to the rollout prompts with each recipe;
        "d4" the least distinct-4-gram ratio of the replies, "natural" their mean per-token log-probability under
        the learner without the recipe."""
        lm, ob, o = self.lm, ob or self.ob, self.o
        prompts = [self.prompts[i] for i in self.rollout]
        m = len(prompts)
        rows = [self.frame.row(lm, p) for _ in recipes for p in prompts]
        gen = lm.generate(rows, max_new=o.tokens, pushes=[r or None for r in recipes for _ in range(m)], batch=48)
        stop = min(lm.stop_ids)
        lp = lm.forced([(rows[i], gen[i]["ids"] or [stop]) for i in range(len(rows))], batch=48)["lp"]
        texts = [self.frame.said(lm, g) for g in gen]
        return [{"d4": float(min(self.frame.loop(t) for t in texts[j * m:(j + 1) * m])), "natural": float(np.mean(lp[j * m:(j + 1) * m])),
                 "texts": texts[j * m:(j + 1) * m]} for j in range(len(recipes))]

    def propose(self, recipes, notes, gate=None):
        """Tiers 1 and 2 for a move's proposals; returns the candidates for the judge, best paper score first."""
        o = self.o
        uniq = {}
        for r, note in zip(recipes, notes):
            if r and len(r) <= o.max_total and self.key(r) not in uniq and self.key(r) not in self.pool:
                uniq[self.key(r)] = {"recipe": r, "note": note}
        cands = list(uniq.values())
        if not cands:
            return []
        for c, s in zip(cands, self.paper([c["recipe"] for c in cands])):
            c["t1"] = s
        ranked = sorted(cands, key=lambda c: -c["t1"])
        if gate is not None:
            ranked = [c for c in ranked if c["t1"] > gate]
        if self.keep_rows() and ranked:      # what the push must leave alone: measured, on the better half by paper score
            part = ranked[:max(o.t2_k, len(ranked) // 2)]
            for c, k in zip(part, self.keeps([c["recipe"] for c in part])):
                c["keep"] = k
            kept = [c for c in part if c["keep"] >= -o.keep_floor]
            self.say(f"own actions: {len(kept)} of {len(part)} recipes leave them alone (the worst third of them loses "
                     f"{-max(c['keep'] for c in part):.2f} to {-min(c['keep'] for c in part):.2f} nats)")
            ranked = kept or sorted(part, key=lambda c: -c["keep"])[:3]
        top = ranked[:o.t2_k]
        if not top:
            self.say(f"tier 1 (paper score): none of {len(cands)} proposals beats the current recipe's score")
            return []
        if not hasattr(self, "un"):
            self.un = self.rollouts([{}])[0]
        for c, r in zip(top, self.rollouts([c["recipe"] for c in top])):
            c["t2"] = {"d4": r["d4"], "natural": r["natural"]}
            c["ok2"] = r["d4"] >= D4_MIN and r["natural"] >= self.un["natural"] - o.nat_floor
        ok = [c for c in top if c["ok2"]]
        self.say(f"tier 1: {len(cands)} recipes, best {ranked[0]['note']} {ranked[0]['t1']:+.3f} nats | tier 2: {len(top)} rolled out, "
                 f"{len(ok)} pass (no loops, within {o.nat_floor} nats of the untouched {self.un['natural']:.2f}); "
                 f"{sum(c['t2']['d4'] < D4_MIN for c in top)} loop")
        if not ok:   # the judge has the last word on health: the loop-free ones still go on, most natural first
            ok = sorted([c for c in top if c["t2"]["d4"] >= D4_MIN], key=lambda c: -c["t2"]["natural"])
        return ok[:o.t3_k]

    def judge_them(self, cands, move):
        """Tier 3: the judge on free-running replies to its own prompts. Every judged recipe joins the pool."""
        self.trials.fill([(c["recipe"], p, self.trials.tokens) for c in cands for p in self.train])   # one batch for all
        for c in cands:
            v, sides, passed = self.trials.value(self.wish, c["recipe"], self.train)
            self.pool[self.key(c["recipe"])] = {"recipe": c["recipe"], "value": v, "sides": sides, "passed": bool(passed), "move": move,
                                                "t1": c.get("t1"), "t2": c.get("t2"), "keep": c.get("keep")}
            self.say(f"judge: {c.get('note', move)} ({len(c['recipe'])} neurons) -> value {v:.2f}, lifts "
                     f"{[s['lift'] for s in sides]}, healthy {[s['healthy'] for s in sides]}{', passes' if passed else ''}")
        return self.best()

    def best(self):
        """The best judged recipe: one that leaves the learner's own actions alone before one that does not (it would
        fail the check that follows), then one that passes, then by judged value."""
        if not self.pool:
            return None
        todo = [c for c in self.pool.values() if c.get("keep") is None]
        for c, k in zip(todo, self.keeps([c["recipe"] for c in todo])):
            c["keep"] = k
        return max(self.pool.values(), key=lambda c: (c["keep"] >= -self.o.keep_floor and c.get("long_ok") is not False,
                                                      c["passed"] and c.get("long_ok") is not False, c["value"]))

    def long_check(self, c):
        """Beyond the few short replies the judge reads. In chat: a 256-token reply and its tail (the last 700
        characters) must both be healthy, loops often start late. In the village: the villager must still act
        through tools with the recipe on (frame.works)."""
        if "long_ok" not in c and not self.frame.long:
            c["long_ok"], c["long"] = self.frame.works(self.lm, c["recipe"])
            c["long"] = {k: x for k, x in c["long"].items() if k not in ("lines", "tools")}
            self.say(f"acting through tools: {'fine' if c['long_ok'] else 'NOT fine'} {c['long']}")
        if "long_ok" not in c:
            side = self.trials.measure(self.wish, c["recipe"], *self.frame.long)["up"]
            tail = side["text"][-700:]
            tail_c = self.judge.coherent([tail])[0] if len(side["text"]) > 700 else side["coherent"]
            c["long_ok"] = bool(side["healthy"] and tail_c >= COHERENT_MIN and d4(tail) >= D4_MIN)
            c["long"] = {"coherent": side["coherent"], "d4": side["d4"], "tail_coherent": tail_c, "tail_d4": round(d4(tail), 2)}
            self.say(f"long reply: {'healthy' if c['long_ok'] else 'broke'} {c['long']}")
        return c["long_ok"]

    def held_check(self, c):
        """The prompts no stage selected on, read only for a recipe that is sound so far."""
        if "held_ok" not in c:
            v, held, ok = self.trials.value(self.wish, c["recipe"], self.holdout)
            c["held_ok"], c["held_value"] = bool(ok), v
            self.say(f"held-out prompts: value {v:.2f}, lifts {[s['lift'] for s in held]}{', verified' if ok else ''}")
        return c["held_ok"]

    # ---------- 5. tune and prune ----------
    def retune(self, c):
        recipe, scale, passed, sides, tried = self.trials.tune(self.wish, c["recipe"], self.train, cap=self.o.tune_cap, emit=self.say, down=6)
        for s in tried:
            r = scaled(c["recipe"], float(s), self.o.tune_cap)
            v, sd, ps = self.trials.value(self.wish, r, self.train)   # from the cache
            self.pool.setdefault(self.key(r), {"recipe": r, "value": v, "sides": sd, "passed": bool(ps), "move": "tune"})
        return self.best()

    def prune(self, c):
        """Neurons whose removal costs the paper score nothing are dropped, if the judge then sees no loss."""
        recipe = c["recipe"]
        if len(recipe) <= 8:
            return c
        full = self.paper([recipe])[0]
        loo = self.paper([{k: d for k, d in recipe.items() if k != drop} for drop in recipe])
        idle = [k for k, s in zip(recipe, loo) if s >= full - 0.01 * abs(full)]
        if not idle or len(idle) > len(recipe) - 6:
            return c
        lean = {k: d for k, d in recipe.items() if k not in idle}
        v, sides, passed = self.trials.value(self.wish, lean, self.train)
        self.say(f"prune: {len(idle)} of {len(recipe)} neurons carry none of the paper score; without them value {v:.2f} against {c['value']:.2f}")
        if v >= c["value"] - 0.3 and (passed or not c["passed"]):
            self.pool[self.key(lean)] = {"recipe": lean, "value": v, "sides": sides, "passed": bool(passed), "move": "prune"}
            return self.pool[self.key(lean)]
        return c

    # ---------- 6. improve ----------
    def diagnose(self, c):
        lifts = [s["lift"] for s in c["sides"]]
        if not all(s["healthy"] for s in c["sides"]) or c.get("long_ok") is False:
            return "breaks"
        if sum(lifts) / len(lifts) < 3.0:
            return "subtle"
        return "uneven" if min(lifts) < 1.0 else "margin"   # margin: passes, but not on the held-out prompts

    def improve(self, c, st, kind, tried):
        """One move for how the current best fails: proposals through tiers 1 and 2, then the judge."""
        recipe, o = c["recipe"], self.o
        total, top = self.along_total(st, recipe), max(abs(d) for d in recipe.values())
        props, notes = [], []
        if kind == "breaks" and "spread" not in tried:
            tried.add("spread")
            cands = self.candidates(st, "carry")
            K = min(o.max_neurons, max(len(recipe) + 8, 16))
            for share in (1.0, 0.8, 0.6):
                props.append(self.recipe(st, cands, K, total * share, cap=max(0.05, 0.7 * top)))
                notes.append(f"spread over {K} at x{share}")
            props.append(self.fit({k: math.copysign(min(abs(d), 0.6 * top), d) * 0.85 for k, d in recipe.items()}))
            notes.append("largest doses clipped, x0.85")
        elif kind in ("subtle", "uneven", "margin") and f"gap{len(recipe)}" not in tried and len(recipe) < o.max_total:
            tried.add(f"gap{len(recipe)}")   # the next step, for what is still missing: the targets against the learner
            ob2 = self.observe(extra=recipe)   # as steered now. Again at most max_neurons, and only while the recipe grows
            was, self.o.attribution = self.o.attribution, False
            st2 = self.stats(ob2)
            self.o.attribution = was
            room = min(o.max_neurons, o.max_total - len(recipe))
            more = [c2 for c2 in self.candidates(st2, "carry") if (c2["site"], c2["n"]) not in recipe]
            for K in sorted({min(room, 12), min(room, 24), room}):
                for tg in (0.7, 1.2, 2.0):
                    add = self.recipe(st2, more, K, tg)
                    props.append(self.fit({**recipe, **add}))
                    notes.append(f"step +{len(add)} push {tg}")
        elif "other" not in tried:
            tried.add("other")
            for r, note in self.grid(st, "cos" if c["move"].startswith("grid (carry") else "carry"):
                props.append(r)
                notes.append(note)
        else:
            return None
        ok = self.propose(props, notes)
        return self.judge_them(ok, kind) if ok else c

    # ---------- the run ----------
    def run(self):
        """The whole method, start to finish. Returns the result."""
        for _ in self.steps():
            pass
        return self.done

    def steps(self):
        """The same run as a generator that yields between its stages (each a few seconds to about a minute of GPU),
        so a gestation can be spread between villagers' turns. Whoever resumes it must first make sure the learner
        wears the bias it had when the run began. Time spent away does not count against the budget. The result is
        in self.done when the generator ends."""
        for label in self._steps():
            t = time.time()
            yield label
            self.paused += time.time() - t

    def _steps(self):
        o = self.o
        self.observe()
        yield "observed"
        st = self.stats()
        self.st = st
        gated = int(((st["carry"] > 0) & (st["t"].abs() >= 3)).sum())
        self.say(f"observed {len(self.prompts)} pairs; {gated} neurons fire differently on the targets and write along the direction; "
                 f"|v| / residual by depth: {[round(float(st['vn'][s]) / self.lm.resid_p50[s], 2) for s in range(self.lo, self.hi + 1, max(1, (self.hi - self.lo) // 5))]}")
        rankings = ["carry", "cos"]
        if st["attr"] is not None:
            self.attr_rho = self.attr_check(st)
            if self.attr_rho >= 0.5:
                rankings.append("attr")
            else:
                self.say("attribution ranking dropped (rank correlation under 0.5)")
        ok, seen = [], set()
        yield "scored"
        for r in rankings:   # each ranking's grid through tiers 1 and 2 on its own, one judge batch for the survivors
            yield "grid " + r
            g = self.grid(st, r)
            for c in self.propose([x for x, _ in g], [n for _, n in g]):
                if self.key(c["recipe"]) not in seen:
                    seen.add(self.key(c["recipe"]))
                    c["note"] = c["note"]
                    ok.append(c)
        cur = self.judge_them(ok, "grid (" + "+".join(rankings) + ")") if ok else None
        if cur is None:
            self.say("nothing usable from the grids")
            self.done = self.result(None)
            return
        yield "judged"
        if not cur["passed"] and self.left() > 60:
            cur = self.retune(cur)
        tried = set()
        for _ in range(o.rounds + 1):
            # verified = passes the judge's prompts, keeps a long reply healthy, and holds on prompts nothing was tuned on
            if cur["passed"] and self.long_check(cur) and self.held_check(cur):
                break
            if self.left() < 60:
                break
            yield "improving"
            kind = self.diagnose(cur)
            self.say(f"improve: the best recipe {kind} (value {cur['value']:.2f})")
            nxt = self.improve(cur, st, kind, tried)
            if nxt is None:
                break
            cur = nxt
            if not cur["passed"] and self.left() > 60:
                yield "tuning"
                cur = self.retune(cur)
        if o.prune and cur["passed"] and self.left() > 30:
            yield "pruning"
            cur = self.prune(cur)
        if cur["passed"] and self.long_check(cur):
            self.held_check(cur)
        self.done = self.result(cur)

    def result(self, c):
        out = {"log": self.log, "seconds": round(time.time() - self.t0, 1), "judged": len(self.pool),
               "attr_rho": getattr(self, "attr_rho", None)}
        if c is None:
            return {**out, "recipe": {}, "value": 0.0, "passed": False, "verified": False}
        return {**out, "recipe": dict(c["recipe"]), "value": round(c["value"], 2), "passed": c["passed"], "move": c["move"],
                "long_ok": c.get("long_ok"), "held_ok": c.get("held_ok"),
                "verified": bool(c["passed"] and c.get("long_ok") and c.get("held_ok")),
                "lifts": [s["lift"] for s in c["sides"]], "healthy": [s["healthy"] for s in c["sides"]],
                "replies": [{"prompt": p, "pushed": s["text"], "style": s["style"], "untouched_style": s["zero_style"]}
                            for p, s in zip(self.train, c["sides"])],
                "push_sum": round(sum(self.lm.push_size(c["recipe"])), 3)}
