"""The genetic algorithm's operators on personas (section 5). The ingredients of the n-Queens GA + Wisdom of Crowds
paper are kept (a chromosome with fitness and age, selection of the fitter, crossover, mutation, a crowd consensus, a
guard against premature convergence); the operators are chosen for this problem.

A chromosome is a villager's persona in the shared space (shared_space.space): for each of four depth bands, one
number per fitting anchor, saying how much of that anchor's activation is in the direction the villager's bias pushes
its residual stream. Anchors are grouped by theme, so a gene is one (depth band, theme) block: "how its weights shift
it in conflict situations, in the third quarter of its depth". The chromosome is recomputed from the villager's
current bias whenever it is needed: what it became in life is what it passes on.

Everything here is arithmetic on arrays: no model is needed, and the tests run without a GPU.
"""
from dataclasses import dataclass, field

import numpy as np

from ..shared_space.themes import NAMES

MIN_SHARE = 1.0 / 3.0     # each parent supplies at least a third of the genome
LINK = 0.75               # chance that the next depth band of a theme is inherited the way the previous one was
MUTATION_RATE = 0.06      # share of genes mutated at a birth ...
MUTATION_RAISED = 0.18    # ... and when the village's chromosomes have become too similar
MUTATION_SIZE = 0.5       # noise, as a multiple of the gene's own root-mean-square value
FROM_CONSENSUS = 0.5      # share of mutations that copy the gene from the village consensus instead of adding noise
CONVERGED = 0.85          # mean pairwise cosine above which the village counts as converged


@dataclass
class Chromosome:
    values: np.ndarray                 # [bands, fitting anchors] float32
    fitness: float = 0.0
    age: int = 0                       # village days
    meta: dict = field(default_factory=dict)

    def copy(self):
        return Chromosome(self.values.copy(), self.fitness, self.age, dict(self.meta))


def gene_index(anchor_themes, fit):
    """{theme: positions among the fitting anchors}: which columns of a chromosome make up each theme's genes."""
    themes = [anchor_themes[i] for i in fit]
    return {t: np.array([j for j, x in enumerate(themes) if x == t]) for t in NAMES}


def gene_strengths(values, genes):
    """A chromosome as a small table for display: the root-mean-square value of each gene, [bands, themes]."""
    return np.array([[float(np.sqrt(np.mean(values[b][genes[t]] ** 2))) for t in NAMES] for b in range(values.shape[0])])


def gene_means(values, genes):
    """[bands, themes]: the signed mean of each gene. The pattern of a persona, for the heat strip and the sprite."""
    return np.array([[float(values[b][genes[t]].mean()) if len(genes[t]) else 0.0 for t in NAMES] for b in range(values.shape[0])])


def crossover(a, b, genes, rng, link=LINK):
    """A child chromosome from two parents. For each gene the child takes parent A's block, parent B's block, or a
    blend with a random dominance; the next depth band of a theme tends to be inherited the same way (so a theme
    travels together through the depth of the network). Each parent supplies at least a third of the genome: a draw
    outside that is redrawn. Returns (values, plan) with plan[band][theme] = the share of the gene taken from A."""
    bands = a.shape[0]
    for _ in range(200):
        plan = np.zeros((bands, len(NAMES)), np.float32)
        for j in range(len(NAMES)):
            for band in range(bands):
                if band and rng.random() < link:
                    plan[band, j] = plan[band - 1, j]
                else:
                    mode = rng.integers(3)
                    plan[band, j] = 1.0 if mode == 0 else 0.0 if mode == 1 else rng.uniform(0.2, 0.8)
        if MIN_SHARE <= plan.mean() <= 1 - MIN_SHARE:
            break
    else:
        plan[:] = 0.5
    child = np.zeros_like(a)
    for j, t in enumerate(NAMES):
        for band in range(bands):
            cols = genes[t]
            child[band, cols] = plan[band, j] * a[band, cols] + (1 - plan[band, j]) * b[band, cols]
    return child, plan


def mutate(values, genes, rng, rate=MUTATION_RATE, size=MUTATION_SIZE, consensus=None, from_consensus=FROM_CONSENSUS):
    """Small changes to a few genes: noise of `size` times the gene's own root-mean-square value, or the gene copied
    from the village consensus. Returns (values, [(band, theme, "noise" or "consensus")])."""
    out, changed = values.copy(), []
    scale = float(np.sqrt(np.mean(values ** 2))) or 1e-6
    for band in range(values.shape[0]):
        for t in NAMES:
            if rng.random() >= rate:
                continue
            cols = genes[t]
            if consensus is not None and rng.random() < from_consensus:
                out[band, cols] = consensus[band, cols]
                changed.append((band, t, "consensus"))
            else:
                rms = float(np.sqrt(np.mean(values[band, cols] ** 2))) or scale
                out[band, cols] = values[band, cols] + rng.normal(0.0, size * rms, len(cols)).astype(values.dtype)
                changed.append((band, t, "noise"))
    return out, changed


def consensus(chromosomes):
    """Wisdom of Crowds: the average chromosome of the fittest half of the village. It is the village's culture."""
    ranked = sorted(chromosomes, key=lambda c: -c.fitness)
    half = ranked[:max(1, (len(ranked) + 1) // 2)]
    return np.mean([c.values for c in half], axis=0)


def similarity(x, y):
    """Cosine between two chromosomes."""
    x, y = x.ravel(), y.ravel()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


def convergence(chromosomes):
    """Mean pairwise cosine of the village's chromosomes (1 = everyone is the same persona)."""
    v = [c.values for c in chromosomes if np.abs(c.values).sum() > 0]
    if len(v) < 2:
        return 0.0
    return float(np.mean([similarity(v[i], v[j]) for i in range(len(v)) for j in range(i + 1, len(v))]))


def mutation_rate(chromosomes):
    """The guard against premature convergence: once the village's personas are too alike, the next birth mutates
    three times as many genes."""
    return MUTATION_RAISED if convergence(chromosomes) > CONVERGED else MUTATION_RATE


def parent_share(plan):
    return float(plan.mean())
