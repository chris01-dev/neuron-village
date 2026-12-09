"""The bias store: one villager's personality as {(site, neuron): dose}, on disk, with the log of how it got there.

Section 4a: pushing neuron n by a constant is adding dose * W_down[:, n] to that MLP's output, so the whole
personality is one bias vector per MLP site. It is kept sparse and in dose units (fractions of the site's median
residual norm), which is what makes it readable (which neurons, how much) and portable across loads of the same
species; LM.set_bias turns it into the vectors.

Changes are permanent (no decay) but bounded (section 6): `bound` keeps the push at every site, and the sum over
sites, under a budget measured in the same units as a dose. Every change is appended to a log with its cause.

File format: <path>.json holds {"species", "doses": [[site, neuron, dose], ...], "meta"}; <path>.log.jsonl gets
one line per change: {"at", "cause", "changed": [[site, neuron, before, after], ...], "size"}.
"""
import json
import os
import time

# How far a personality may move the residual, in dose units (the norm of the summed write at a site over that
# site's median residual norm). The Explorer's recipes sat between 1.4 and 2.8 "persona displacements" summed over
# their sites and broke past 4; PER_SITE and TOTAL are provisional ceilings until phase 3 measures the strongest
# coherent level per species.
# SITE_NORMED is the per-site ceiling on families whose MLP output passes a norm (Gemma 4), where a push bends a
# fixed-norm write instead of adding to the residual. Measured on Gemma 4 E4B and its Bolt tune (bench/steering,
# five depths, sixteen neurons, after the gain calibration): a site push of 0.05 moves the residual 0.98-1.26 of
# nominal, 0.2 moves 0.83-0.99, 0.35 moves 0.63-0.94, 0.5 moves 0.49-0.87, 1.0 moves 0.27-0.66; one neuron or
# sixteen makes no difference, it is the total at the site that saturates. Past about a quarter of the residual
# norm a dose there buys less and less, so the rest has to go to other sites.
PER_SITE, TOTAL, SITE_NORMED = 0.6, 6.0, 0.25
PRUNE_UNDER = 0.002   # a dose this small is dropped when the bias is pruned (sleep)


class Bias:
    def __init__(self, species, doses=None, meta=None):
        self.species = species
        self.doses = {(int(s), int(n)): float(d) for (s, n), d in (doses or {}).items() if d}
        self.meta = dict(meta or {})
        self._pending = []   # log lines not yet written

    def __len__(self):
        return len(self.doses)

    def copy(self):
        return Bias(self.species, self.doses, self.meta)

    def total(self):
        """Sum of |dose| over all pushed neurons (the paper size of the bias; push_size is what it does)."""
        return sum(abs(d) for d in self.doses.values())

    # ---------- changes ----------
    def _log(self, cause, before):
        keys = set(before) | set(self.doses)
        changed = [[s, n, round(before.get((s, n), 0.0), 4), round(self.doses.get((s, n), 0.0), 4)]
                   for s, n in sorted(keys) if abs(before.get((s, n), 0.0) - self.doses.get((s, n), 0.0)) > 1e-9]
        if changed:
            self._pending.append({"at": round(time.time(), 2), "cause": cause, "changed": changed,
                                  "size": round(self.total(), 4)})
        return changed

    def add(self, delta, cause):
        """Adds delta = {(site, neuron): dose} to the bias. cause is a small dict saying why (who, what was said,
        which mechanism): it goes to the log with the neurons and amounts. Returns what changed."""
        before = dict(self.doses)
        for (s, n), d in delta.items():
            x = self.doses.get((int(s), int(n)), 0.0) + float(d)
            if abs(x) < 1e-9:
                self.doses.pop((int(s), int(n)), None)
            else:
                self.doses[(int(s), int(n))] = x
        return self._log(cause, before)

    def replace(self, doses, cause):
        """Sets the whole bias (a rollback, a founder's seeding, a birth)."""
        before = dict(self.doses)
        self.doses = {(int(s), int(n)): float(d) for (s, n), d in doses.items() if d}
        return self._log(cause, before)

    def scale(self, factor, cause):
        before = dict(self.doses)
        self.doses = {k: d * factor for k, d in self.doses.items()}
        return self._log(cause, before)

    def prune(self, under=PRUNE_UNDER, cause=None):
        """Drops doses too small to matter (done during sleep)."""
        before = dict(self.doses)
        self.doses = {k: d for k, d in self.doses.items() if abs(d) >= under}
        return self._log(cause or {"kind": "prune", "under": under}, before)

    def bound(self, lm, per_site=None, total=TOTAL, cause=None):
        """Keeps the push within budget: every site whose push exceeds per_site is scaled down to it, then the whole
        bias if the sum over sites exceeds total. Returns {"sites": {site: factor}, "all": factor} (empty when
        nothing had to change). per_site defaults to PER_SITE, or SITE_NORMED where a norm follows the MLP."""
        before = dict(self.doses)
        report = {"sites": {}, "all": 1.0}
        size = lm.push_size(self.doses)
        for s, x in enumerate(size):
            cap = per_site if per_site is not None else (SITE_NORMED if lm.sites[s].post is not None else PER_SITE)
            if x > cap:
                f = cap / x
                report["sites"][s] = round(f, 4)
                for k in [k for k in self.doses if k[0] == s]:
                    self.doses[k] *= f
                size[s] = cap
        if sum(size) > total:
            report["all"] = round(total / sum(size), 4)
            self.doses = {k: d * report["all"] for k, d in self.doses.items()}
        self._log(cause or {"kind": "bound", **{k: v for k, v in report.items() if v not in ({}, 1.0)}}, before)
        return report if (report["sites"] or report["all"] != 1.0) else {}

    # ---------- the model ----------
    def apply(self, lm):
        """Makes this bias the loaded model's personality."""
        if lm.key != self.species:
            raise ValueError(f"a bias of species {self.species!r} cannot be applied to {lm.key!r}: neurons are not "
                             "comparable across species (that is what the shared space is for)")
        lm.set_bias(self.doses)

    # ---------- disk ----------
    def save(self, path):
        """Writes <path>.json (atomically) and appends the pending log lines to <path>.log.jsonl."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        body = {"species": self.species, "meta": self.meta,
                "doses": [[s, n, round(d, 6)] for (s, n), d in sorted(self.doses.items())]}
        with open(path + ".json.tmp", "w", encoding="utf-8") as f:
            json.dump(body, f)
        os.replace(path + ".json.tmp", path + ".json")
        if self._pending:
            with open(path + ".log.jsonl", "a", encoding="utf-8") as f:
                for line in self._pending:
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
            self._pending = []

    @classmethod
    def load(cls, path):
        with open(path + ".json", encoding="utf-8") as f:
            body = json.load(f)
        return cls(body["species"], {(s, n): d for s, n, d in body["doses"]}, body.get("meta"))

    @staticmethod
    def read_log(path):
        if not os.path.exists(path + ".log.jsonl"):
            return []
        with open(path + ".log.jsonl", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
