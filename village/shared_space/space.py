"""A coordinate system shared by all species (section 4c).

Species have different layers, widths and neurons, so nothing inside two of them can be compared directly. What they
can all do is read the same text. Every species reads the same ~3,000 anchor lines as if each were its own turn,
and the centered mean residual of each anchor at each MLP site is kept: A_s, one row per anchor.

A direction v at a site (a persona is one direction per site) is written in anchor coordinates, one number per
anchor, and those numbers mean the same thing in every species because the anchors are the same text. There are two
ways to do it, and they are each other's duals:

  "profile"  how the direction lines up with every anchor's activation: p = A v. Decoding in another species solves
             for the direction with the same profile (ridge regression): u = argmin |A' u - p|^2 + lambda |u|^2.
             This is the brief's description, and the "relative representation" of arXiv 2209.15430. It is exact
             when the two spaces are rotations of each other.
  "mix"      which weighted mix of anchor activations the direction is: c = argmin |A^T c - v|^2 + lambda |c|^2, i.e.
             c = (A A^T + lambda)^-1 A v. Decoding mixes the other species' activations of the same anchors:
             u = A'^T c. This is ridge regression from one space to the other in its dual form (the "learned
             linear translation" of arXiv 2503.04429), and it is exact for any linear relation between the spaces.

The two are compared on held-out anchors for every species pair (scripts/phase2_shared_space.py); KIND is the one
that translates better, and the chromosome uses it.

Units. Anchor rows are divided by the site's typical centered-anchor norm, and directions are in dose units
(residual vector over the site's median residual norm), so coordinates are dimensionless and comparable across
sites and species. A decoded direction has the right orientation; its length is set by whoever uses it (a child's
push is matched to its parents').

Sites are matched by relative depth and then by what translates best on held-out anchors (`match_sites`). A
chromosome is the coordinates averaged over the sites of each of four depth bands: [4, fitting anchors], read by
theme.

Anchors are split by index: 80% fit the maps (and are the coordinates), 10% choose lambda and the site matching,
10% are only ever used to report quality.
"""
import json
import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANCHORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anchors.jsonl")
CACHE = os.path.join(ROOT, "data", "cache", "anchors")
ANCHOR_PROMPT = "Say something."     # the same neutral turn before every anchor, in every species
BANDS = 4
SKIP_FIRST, SKIP_LAST = 2, 4         # sites outside the band used for personas (the Explorer's _band)
ALPHAS = (0.003, 0.03, 0.1, 0.3, 1.0)   # ridge strengths tried, as multiples of the mean eigenvalue of the Gram matrix
# The strength in use. Measured across architectures (twelve ordered pairs, middle site, the anchors that choose):
# 0.003 -> 0.74, 0.03 -> 0.83, 0.1 -> 0.85, 0.3 -> 0.86, 1.0 -> 0.85. At home a weak ridge is best (0.003: 0.994,
# 0.3: 0.96), which is why it must not be chosen at home: a map fitted to bring a species' own directions back is
# over-fitted to that species.
ALPHA = 0.3
WINDOW = 0.12                        # a site may be matched to sites within this much relative depth
KIND = "mix"                         # the coordinates in use; see the module docstring and bench/shared_space


def load_anchors():
    with open(ANCHORS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split(n):
    """(fit, choose, report) index arrays: of every ten anchors eight fit, one chooses, one reports."""
    idx = np.arange(n)
    return idx[(idx % 10) < 8], idx[(idx % 10) == 8], idx[(idx % 10) == 9]


def path_for(key):
    return os.path.join(CACHE, f"{key}.npy")


def capture(lm, anchors=None, batch=48):
    """Reads every anchor as the species' own turn, with no personality bias, and saves the mean residual over the
    anchor's tokens at every site: float16 [anchors, sites, hidden]."""
    anchors = anchors or load_anchors()
    head = lm.ids_of([{"role": "user", "content": ANCHOR_PROMPT}])
    rows = [(head, lm.reply_ids(a["text"], limit=48)) for a in anchors]
    was, lm.bias_on = lm.bias_on, False
    try:
        out = np.zeros((len(rows), lm.S, lm.hidden), np.float16)
        for lo in range(0, len(rows), 512):   # in pieces: [512, S, hidden] float32 on the GPU at a time
            resid = lm.forced(rows[lo:lo + 512], capture=True, want_lp=False, batch=batch)["resid"]
            out[lo:lo + len(resid)] = torch.stack(resid).cpu().numpy().astype(np.float16)
    finally:
        lm.bias_on = was
    os.makedirs(CACHE, exist_ok=True)
    np.save(path_for(lm.key) + ".tmp.npy", out)
    os.replace(path_for(lm.key) + ".tmp.npy", path_for(lm.key))
    meta = {"species": lm.key, "sites": lm.S, "hidden": lm.hidden, "anchors": len(rows), "resid_p50": lm.resid_p50}
    with open(path_for(lm.key) + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return out.shape


def bands_of(S, n=BANDS):
    """The sites of each depth band: the usable sites (not the first two, not the last four) in n equal groups."""
    return [list(map(int, g)) for g in np.array_split(np.arange(SKIP_FIRST, S - SKIP_LAST), n)]


class Side:
    """One species' anchors, ready for the arithmetic: per site the centered, scaled anchor matrix and, on demand,
    the ridge solves. Kept on disk as a memory map; a site goes to the device when it is asked for."""

    def __init__(self, key, dev="cuda", alpha=ALPHA):
        self.key, self.dev, self.alpha = key, dev, alpha
        self.raw = np.load(path_for(key), mmap_mode="r")
        with open(path_for(key) + ".json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.n, self.S, self.H = self.raw.shape
        self.fit, self.choose, self.report = split(self.n)
        self.bands = bands_of(self.S)
        self._A, self._chol = {}, {}

    def A(self, s):
        """[anchors, hidden] float32 on the device: site s, centered on the fitting anchors and divided by their
        typical norm."""
        if s not in self._A:
            if len(self._A) > 12:
                self._A.pop(next(iter(self._A)))
            x = torch.tensor(np.asarray(self.raw[:, s], dtype=np.float32), device=self.dev)
            x = x - x[self.fit].mean(0)
            self._A[s] = x / x[self.fit].norm(dim=1).mean()
        return self._A[s]

    def _solver(self, s, alpha):
        """(Cholesky factor of A^T A + lambda I, the fitting rows of A) for site s. One hidden x hidden solve serves
        both kinds: (A A^T + l)^-1 A v = A (A^T A + l)^-1 v."""
        alpha = self.alpha if alpha is None else alpha
        if (s, alpha) not in self._chol:
            if len(self._chol) > 12:
                self._chol.pop(next(iter(self._chol)))
            A = self.A(s)[self.fit]
            G = A.T @ A
            lam = alpha * float(torch.trace(G)) / self.H
            self._chol[(s, alpha)] = (torch.linalg.cholesky(G + lam * torch.eye(self.H, device=self.dev)), A)
        return self._chol[(s, alpha)]

    def encode(self, s, v, kind=None, alpha=None):
        """Directions v [k, hidden] (or [hidden]) at site s in anchor coordinates: [k, fitting anchors]."""
        v = torch.as_tensor(v, dtype=torch.float32, device=self.dev).reshape(-1, self.H)
        L, A = self._solver(s, alpha)
        if (kind or KIND) == "profile":
            return v @ A.T
        return torch.cholesky_solve(v.T, L).T @ A.T

    def decode(self, s, q, kind=None, alpha=None):
        """Anchor coordinates q [k, fitting anchors] as directions at site s: [k, hidden]."""
        q = torch.as_tensor(q, dtype=torch.float32, device=self.dev).reshape(-1, len(self.fit))
        L, A = self._solver(s, alpha)
        if (kind or KIND) == "profile":
            return torch.cholesky_solve((q @ A).T, L).T
        return q @ A

    # ---------- chromosomes ----------
    def chromosome(self, vecs, kind=None):
        """A persona in the shared space: vecs [sites, hidden] (each site's write vector in dose units, zeros where
        nothing is pushed) -> [bands, fitting anchors], the coordinates averaged over the sites of each depth band."""
        vecs = torch.as_tensor(vecs, dtype=torch.float32, device=self.dev)
        return torch.stack([torch.stack([self.encode(s, vecs[s], kind)[0] for s in band]).mean(0) for band in self.bands])

    def express(self, chrom, kind=None):
        """A chromosome [bands, fitting anchors] as directions in this species: [sites, hidden], zeros outside the
        bands. Every site of a band gets the direction the band's coordinates stand for there."""
        chrom = torch.as_tensor(chrom, dtype=torch.float32, device=self.dev)
        out = torch.zeros(self.S, self.H, device=self.dev)
        for b, band in enumerate(self.bands):
            for s in band:
                out[s] = self.decode(s, chrom[b], kind)[0]
        return out


def _pairs(rows, seed=0):
    """Each held-out anchor with another one: a direction is the difference of two activations, as a persona is."""
    perm = np.random.default_rng(seed).permutation(len(rows))
    return rows, rows[np.where(perm == np.arange(len(rows)), (perm + 1) % len(rows), perm)]


def translate_quality(src, dst, s, t, rows, kind=None, alpha=None):
    """How well site s of src translates to site t of dst, on anchors `rows` that fitted nothing. The directions
    translated are differences between two held-out anchors' activations in src ("more like this line, less like
    that one"); each is encoded, decoded in dst, and compared with the difference the same two anchors really have
    in dst. Returns (mean cosine, share for which the right difference is the nearest of all the pairs')."""
    i, j = _pairs(rows)
    u = dst.decode(t, src.encode(s, src.A(s)[i] - src.A(s)[j], kind, alpha), kind, alpha)
    y = dst.A(t)[i] - dst.A(t)[j]
    sim = torch.nn.functional.normalize(u, dim=1) @ torch.nn.functional.normalize(y, dim=1).T
    return float(sim.diag().mean()), float((sim.argmax(1) == torch.arange(len(rows), device=sim.device)).float().mean())


def match_sites(src, dst, kind=None, alpha=None):
    """For every usable site of src the site of dst it translates to best: candidates within WINDOW of the same
    relative depth, chosen on the `choose` anchors. Returns {s: (t, cosine on choose)}."""
    out = {}
    for s in range(SKIP_FIRST, src.S - SKIP_LAST):
        rel = (s + 0.5) / src.S
        cands = [t for t in range(SKIP_FIRST, dst.S - SKIP_LAST) if abs((t + 0.5) / dst.S - rel) <= WINDOW]
        best = max((translate_quality(src, dst, s, t, src.choose, kind, alpha)[0], t) for t in cands)
        out[s] = (best[1], round(best[0], 4))
    return out


def alpha_sweep(sides, pairs, kind=None):
    """Mean translation cosine per ridge strength over species pairs [(a, b)] of different architectures: middle site
    to the site of the same relative depth, on the anchors that choose. {alpha: cosine}."""
    out = {}
    for al in ALPHAS:
        cos = []
        for a, b in pairs:
            s = sides[a].S // 2
            t = min(range(sides[b].S), key=lambda x: abs((x + 0.5) / sides[b].S - (s + 0.5) / sides[a].S))
            cos.append(translate_quality(sides[a], sides[b], s, t, sides[a].choose, kind, al)[0])
        out[al] = round(float(np.mean(cos)), 4)
    return out
