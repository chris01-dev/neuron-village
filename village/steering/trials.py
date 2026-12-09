"""How a recipe is measured: free-running replies with it pushed, untouched and reversed, read by the judge. The
Explorer's _trial / _measure / _value / _tune (brain.py) and its fixed-shape batching (brain_persona._prefill).

A recipe is {(site, neuron): dose}, pushed on top of whatever personality bias the villager already has. A trial
is greedy and deterministic, so it is cached per (bias, recipe, prompt, length).

Batches have a fixed shape. The Explorer measured why: a greedy reply depends on the shape of the batch it was
generated in (bf16 kernels round differently per shape, and 256 greedy tokens amplify one flipped token into
another text) but not on what the other rows hold. So every batch here has FILL_ROWS rows and is padded to the
length of the longest prompt this object was given, by a filler row: a trial is then a function of (recipe, prompt,
length) alone, whatever is judged beside it.

Steering is by neurons only (rule 1): a pushed row holds user turns and nothing else, and none of the texts in
`banned` (a persona description that exists offline, during founder seeding) may appear in it.
"""
import hashlib
import math

from .health import d4, healthy

FILL_ROWS = 24
PROBE_TOKENS = 96            # the Explorer's "probe_tokens"
LIFT, MIN_LIFT = 3.0, 1.0    # a recipe passes when its mean judged lift reaches LIFT and every prompt's MIN_LIFT


def user(prompt):
    return [{"role": "user", "content": prompt}]


def assert_neurons_only(messages, pushes=None, banned=()):
    """The Explorer's first rule, checked wherever a pushed row is built: a row that carries pushes holds user turns
    only and none of the persona texts in `banned`."""
    if not pushes:
        return True
    if any(m.get("role") != "user" for m in messages):
        raise AssertionError("steering is by neurons only: a pushed row must not carry a system prompt")
    text = " ".join(str(m.get("content", "")) for m in messages)
    for b in banned:
        if b and b in text:
            raise AssertionError("steering is by neurons only: persona text found in a pushed row's prompt")
    return True


def rounded(recipe):
    return {k: round(float(d), 3) for k, d in recipe.items() if round(float(d), 3)}


def scaled(recipe, scale, cap=None):
    """Every dose times scale, rounded as recipes are; with cap, no dose grows past it (one already past it stays
    where it is). The Explorer's _scaled."""
    out = {}
    for k, d in recipe.items():
        x = d * scale
        if cap is not None and abs(x) > max(cap, abs(d)):
            x = math.copysign(max(cap, abs(d)), d)
        if round(x, 3):
            out[k] = round(x, 3)
    return out


def utility(side):
    """A broken reply never outranks a healthy one, however on-topic its words."""
    return side["lift"] if side["healthy"] else side["lift"] - 10


class Trials:
    def __init__(self, lm, judge, prompts=(), banned=(), tokens=PROBE_TOKENS):
        self.lm, self.judge, self.banned, self.tokens = lm, judge, tuple(banned), tokens
        self.pool = list(prompts)       # every prompt a judged trial can have: the filler is the longest of them
        self._tcache, self._ncache = {}, {}
        self.generated = 0              # rows generated (not served from the cache), for the benchmark

    # ---------- keys ----------
    def _bias_sig(self):
        b = self.lm.bias
        return hashlib.sha1(repr(sorted((k, round(v, 5)) for k, v in b.items())).encode()).hexdigest()[:10] if b else ""

    def key(self, recipe, prompt, max_new):
        return self._bias_sig(), tuple(sorted(rounded(recipe).items())), prompt, max_new

    # ---------- generation ----------
    def fill(self, items, neutrals=()):
        """Generates the trials of several recipes in fixed-shape batches and caches them. items = [(recipe, prompt,
        max_new)]; neutrals = [(prompt, max_new)] whose untouched reply is wanted too. Per recipe two rows, pushed
        and reversed; the untouched reply is generated once per (bias, prompt, length)."""
        sig = self._bias_sig()
        todo, seen = [], set()
        for recipe, p, m in items:
            k = self.key(recipe, p, m)
            if k not in self._tcache and k not in seen:
                seen.add(k)
                todo.append((rounded(recipe), p, m, k))
        need0 = list(dict.fromkeys([(p, m) for _, p, m, _ in todo] + list(neutrals)))
        need0 = [pm for pm in need0 if (sig,) + pm not in self._ncache]
        if not todo and not need0:
            return
        rows, pushes, limits, ups = [], [], [], []
        for p, m in need0:
            rows.append(user(p)); pushes.append(None); limits.append(m)
        for recipe, p, m, _ in todo:
            ups.append(len(rows))
            rows += [user(p), user(p)]
            pushes += [recipe, {k: -d for k, d in recipe.items()}]
            limits += [m, m]
        for r, pu in zip(rows, pushes):
            assert_neurons_only(r, pu, self.banned)
        for p in dict.fromkeys(r[0]["content"] for r in rows):
            if p not in self.pool:
                self.pool.append(p)
        anchor = user(max(self.pool, key=lambda q: len(self.lm.ids_of(user(q)))))
        gen, per = [None] * len(rows), FILL_ROWS - 1
        for lo in range(0, len(rows), per):
            hi = min(len(rows), lo + per)
            pad = FILL_ROWS - (hi - lo)
            got = self.lm.generate(rows[lo:hi] + [anchor] * pad, limits[lo:hi] + [1] * pad,
                                   pushes=pushes[lo:hi] + [None] * pad, batch=FILL_ROWS)
            gen[lo:hi] = got[:hi - lo]
        self.generated += len(rows)
        for (p, m), g in zip(need0, gen):
            self._ncache[(sig, p, m)] = g["text"]
        if len(self._tcache) > 4000:
            self._tcache.clear()
        for (recipe, p, m, k), r in zip(todo, ups):
            self._tcache[k] = [gen[r]["text"], self._ncache[(sig, p, m)], gen[r + 1]["text"]]

    def trial(self, recipe, prompt, max_new=None):
        """(UP, NEUTRAL, DOWN) replies: the recipe pushed, untouched, and reversed."""
        max_new = max_new or self.tokens
        self.fill([(recipe, prompt, max_new)])
        return list(self._tcache[self.key(recipe, prompt, max_new)])

    # ---------- judged ----------
    def measure(self, wish, recipe, prompt, max_new=None, both=False):
        """One prompt through the recipe, judged: {"up": side, "down": side or None, "zero": side} with side =
        {style, coherent, d4, lift, healthy, text}. lift = judged style minus the untouched reply's."""
        up, zero, down = self.trial(recipe, prompt, max_new)
        texts = [up, zero] + ([down] if both else [])
        js = self.judge.judge(wish, texts, [prompt] * len(texts))
        z = {"style": js[1][0], "coherent": js[1][1], "d4": round(d4(zero), 2), "lift": 0.0, "healthy": True, "text": zero}

        def side(text, j):
            loop = round(d4(text), 2)
            return {"style": j[0], "coherent": j[1], "d4": loop, "lift": round(j[0] - z["style"], 2),
                    "zero_style": z["style"], "healthy": healthy(j[1], loop), "text": text}

        return {"up": side(up, js[0]), "zero": z, "down": side(down, js[2]) if both else None}

    def value(self, wish, recipe, prompts, clip=None, max_new=None):
        """Judged result of a recipe on a prompt set: (value, sides, passed). value = mean utility, each healthy lift
        capped at clip when given (so a prompt near the ceiling cannot hide a lagging one); passed = every reply
        healthy, mean lift >= LIFT and every prompt's lift >= MIN_LIFT."""
        max_new = max_new or self.tokens
        self.fill([(recipe, p, max_new) for p in prompts])   # one batch for the whole prompt set
        sides = [self.measure(wish, recipe, p, max_new)["up"] for p in prompts]
        u = (lambda s: min(s["lift"], clip) if s["healthy"] else s["lift"] - 10) if clip else utility
        value = sum(u(s) for s in sides) / len(sides)
        lifts = [s["lift"] for s in sides]
        passed = all(s["healthy"] for s in sides) and sum(lifts) / len(lifts) >= LIFT and min(lifts) >= MIN_LIFT
        return value, sides, passed

    def tune(self, wish, recipe, prompts, cap=None, emit=None, down=3):
        """One scale for every dose, judged on all the prompts (the Explorer's _tune): down by x0.8 while a reply
        breaks, up by x1.25 while all are healthy but the lift is short, then up to two geometric-mean steps between
        the last healthy and the first broken scale. Returns (recipe at the handed-over scale, scale, passed, sides,
        {scale: value}). When no scale passes, the best one that measured is handed over, preferring unbroken ones.
        down: how many x0.8 steps to try while a reply breaks (the Explorer's three reach x0.51; phase 1 found that
        too few on Gemma, whose neurons have a smaller natural range, so imitation asks for six: x0.26)."""
        tried = {}

        def at(scale):
            tried[scale] = self.value(wish, scaled(recipe, scale, cap), prompts)
            if emit:
                emit(f"tune: doses x{scale:.2f} -> value {tried[scale][0]:.2f}"
                     f"{', passes' if tried[scale][2] else ''}{', a reply broke' if broken(tried[scale][1]) else ''}")
            return tried[scale]

        broken = lambda sides: any(not s["healthy"] for s in sides)   # noqa: E731
        v, det, ok = at(1.0)
        lo, hi = (None, 1.0) if broken(det) else (1.0, None)
        scale = 1.0
        if not ok:
            for f in ([0.8] * down if hi else [1.25, 1.25, 1.3]):
                scale = round(scale * f, 3)
                v, det, ok = at(scale)
                if ok:
                    break
                if broken(det):
                    hi = scale if hi is None or scale < hi else hi
                else:
                    lo = scale if lo is None or scale > lo else lo
                if lo is not None and hi is not None:
                    break
            for _ in range(2):
                if ok or lo is None or hi is None:
                    break
                scale = round((lo * hi) ** 0.5, 3)
                v, det, ok = at(scale)
                if not ok:
                    if broken(det):
                        hi = scale
                    else:
                        lo = scale
        if not ok:
            scale = max(tried, key=lambda s: (not broken(tried[s][1]), tried[s][0]))
            v, det, ok = tried[scale]
        return scaled(recipe, scale, cap), scale, ok, det, {s: round(t[0], 2) for s, t in tried.items()}
