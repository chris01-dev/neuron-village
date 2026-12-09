"""The light size of imitation by contrast, for experience (section 6 and the addendum): scoring and one small step
only, on activations of turns the villager has just taken. No rollouts and no judge here: whoever calls this runs the
language check and rolls back (world.experience).

Two steps use it:
  reinforcement  the state the villager was in during an interaction = its activations on its own lines minus its
                 running baseline. A step toward that state after a good experience, away from it after a bad one.
  influence      the other villager's lines run through this villager as if it had said them, against its own lines
                 at the same prompts. A step toward the other's manner after a good experience, away after a bad one.

Both pick neurons the way 4b does: the neuron differs consistently and it writes along the direction of the
difference (carry > 0), ranked by carry, a few per site, doses proportional to |cos|. With one to three turns per
interaction there is no paired t statistic worth the name, so consistency is measured against how much the neuron
varies across the villager's turns anyway: the running variance of the baseline.
"""
import math

import torch

Z_MIN = 3.0          # a neuron's difference must stand this many standard errors out of its usual variation
K = 16               # neurons per step (never more than 32)
PER_SITE = 6
DOSE_CAP = 0.35
RATE = 0.05          # the baseline is an exponential average over about the last twenty turns
WARMUP = 6           # turns the baseline must have seen before it is used


class Baseline:
    """A villager's running baseline: the mean of its neuron activations and of its residuals over its own turns, and
    how much each neuron varies from turn to turn."""

    def __init__(self):
        self.n, self.mean, self.var, self.resid = 0, None, None, None

    def ready(self):
        return self.n >= WARMUP

    def update(self, acts, resid):
        """acts [T, S, inter], resid [T, S, hidden]: the turns just taken."""
        for a, r in zip(acts, resid):
            if self.n == 0:
                self.mean, self.var, self.resid = a.clone(), torch.zeros_like(a), r.clone()
            else:
                rate = max(RATE, 1.0 / (self.n + 1))
                delta = a - self.mean
                self.mean = self.mean + rate * delta
                self.var = (1 - rate) * (self.var + rate * delta * delta)
                self.resid = self.resid + rate * (r - self.resid)
            self.n += 1

    def std(self):
        """Per neuron, with a floor of a twentieth of the site's median: a neuron that never moved has no claim to
        a large z."""
        s = self.var.sqrt()
        return torch.maximum(s, 0.05 * s.median(dim=1, keepdim=True).values.clamp(min=1e-6))

    def state(self):
        return {"n": self.n, "mean": self.mean, "var": self.var, "resid": self.resid}

    @classmethod
    def from_state(cls, s, device=None):
        b = cls()
        b.n = s["n"]
        b.mean, b.var, b.resid = (None if s[k] is None else s[k].to(device) for k in ("mean", "var", "resid"))
        return b


def band(lm):
    """The sites a step may touch: the first two act on raw tokens, the last few write tokens (as in imitate)."""
    return range(2, lm.S - 4)


def choose(lm, d, z, v, k=K, per_site=PER_SITE):
    """4b's choice on a difference: d [S, inter] the mean activation difference, z its consistency, v [S, hidden] the
    residual difference. Returns [(site, neuron, cos, carry)], best carry first: neurons with |z| >= Z_MIN whose
    natural push along v is positive, at most per_site per site, k in all."""
    found = []
    with torch.inference_mode():
        for s in band(lm):
            vn = float(v[s].norm())
            if vn < 1e-8:
                continue
            W = lm.write_dirs(s)
            proj = W @ (v[s] / vn)                                   # ||w|| * cos
            del W
            cos = proj / lm.write_norm[s].clamp(min=1e-8)
            carry = d[s] * proj / lm.resid_p50[s]
            score = torch.where((carry > 0) & (z[s].abs() >= Z_MIN), carry, torch.zeros_like(carry))
            vals, idx = score.topk(min(per_site, score.numel()))
            for val, n in zip(vals.tolist(), idx.tolist()):
                if val > 0:
                    found.append((s, n, float(cos[n]), val))
    found.sort(key=lambda c: -c[3])
    return found[:k]


def sized(lm, chosen, size, sign=1.0):
    """The chosen neurons as doses proportional to |cos|, pushing along v (sign +1) or against it (-1), scaled so that
    the push summed over sites is `size` (in dose units; a founder's whole persona is 1.3 to 3.2)."""
    if not chosen or size <= 0:
        return {}
    raw = {(s, n): sign * math.copysign(abs(cos), cos) for s, n, cos, _ in chosen}
    total = sum(lm.push_size(raw))
    if total <= 0:
        return {}
    f = size / total
    return {k: max(-DOSE_CAP, min(DOSE_CAP, x * f)) for k, x in raw.items()}


def reinforcement(lm, base, acts, resid, size, sign):
    """A step toward (sign +1) or away from (-1) the state of the turns in acts [T, S, inter] / resid [T, S, hidden],
    measured against the villager's baseline. Returns ({(site, neuron): dose}, how many neurons qualified)."""
    with torch.inference_mode():
        T = acts.shape[0]
        d = acts.mean(0) - base.mean
        z = d / (base.std() / math.sqrt(T))
        v = resid.mean(0) - base.resid
    chosen = choose(lm, d, z, v)
    return sized(lm, chosen, size, sign), len(chosen)


def influence(lm, base, acts_own, resid_own, acts_other, resid_other, size, sign):
    """A step toward (sign +1) or away from (-1) the other's manner: the other's lines as this villager's own turns
    (acts_other, at the same prompts) against the lines it really said (acts_own)."""
    with torch.inference_mode():
        T = acts_own.shape[0]
        d = (acts_other - acts_own).mean(0)
        z = d / (base.std() * math.sqrt(2.0 / T))
        v = (resid_other - resid_own).mean(0)
    chosen = choose(lm, d, z, v)
    return sized(lm, chosen, size, sign), len(chosen)
