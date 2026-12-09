"""The genetic operators on made-up chromosomes (no GPU, no models)."""
import numpy as np

from village.genetics import chromosome as ch
from village.genetics.probes import PROBES
from village.shared_space.themes import NAMES
from village.steering.imitate import HOLDOUT, OBS, TRAIN
from village.world.spoken import HOLDOUT_LINES, OBS_LINES, TRAIN_LINES


def _genes(per=5):
    themes = [t for t in NAMES for _ in range(per)]
    return ch.gene_index(themes, range(len(themes))), len(themes)


def test_crossover_takes_at_least_a_third_from_each_parent():
    genes, n = _genes()
    rng = np.random.default_rng(0)
    a, b = np.ones((4, n), np.float32), -np.ones((4, n), np.float32)
    for _ in range(50):
        child, plan = ch.crossover(a, b, genes, rng)
        assert ch.MIN_SHARE <= ch.parent_share(plan) <= 1 - ch.MIN_SHARE
        for j, t in enumerate(NAMES):                      # a gene is inherited as a block
            for band in range(4):
                block = child[band, genes[t]]
                assert np.allclose(block, block[0]) and np.isclose(block[0], 2 * plan[band, j] - 1, atol=1e-5)


def test_neighbouring_bands_of_a_theme_travel_together():
    genes, n = _genes()
    rng = np.random.default_rng(1)
    a, b = np.ones((4, n), np.float32), -np.ones((4, n), np.float32)
    same = total = 0
    for _ in range(200):
        _, plan = ch.crossover(a, b, genes, rng)
        same += int((plan[1:] == plan[:-1]).sum())
        total += plan[1:].size
    assert same / total > 0.7                              # linked far more often than three free draws would be


def test_mutation_touches_few_genes_and_can_copy_the_consensus():
    genes, n = _genes()
    rng = np.random.default_rng(2)
    values = rng.standard_normal((4, n)).astype(np.float32)
    cons = np.full((4, n), 9.0, np.float32)
    out, changed = ch.mutate(values, genes, rng, rate=0.1, consensus=cons)
    assert 0 < len(changed) < 30
    for band, t, how in changed:
        block = out[band, genes[t]]
        assert np.allclose(block, 9.0) if how == "consensus" else not np.allclose(block, values[band, genes[t]])
    untouched = [(b, t) for b in range(4) for t in NAMES if (b, t) not in {(x[0], x[1]) for x in changed}]
    assert all(np.array_equal(out[b, genes[t]], values[b, genes[t]]) for b, t in untouched)


def test_consensus_is_the_fittest_half():
    genes, n = _genes()
    cs = [ch.Chromosome(np.full((4, n), float(i), np.float32), fitness=i / 10) for i in range(6)]
    assert np.allclose(ch.consensus(cs), 4.0)              # the mean of 3, 4, 5


def test_convergence_raises_the_mutation_rate():
    genes, n = _genes()
    rng = np.random.default_rng(3)
    apart = [ch.Chromosome(rng.standard_normal((4, n)).astype(np.float32)) for _ in range(6)]
    base = rng.standard_normal((4, n)).astype(np.float32)
    alike = [ch.Chromosome(base + 0.05 * rng.standard_normal((4, n)).astype(np.float32)) for _ in range(6)]
    assert ch.mutation_rate(apart) == ch.MUTATION_RATE and ch.mutation_rate(alike) == ch.MUTATION_RAISED


def test_gene_strengths_table():
    genes, n = _genes()
    v = np.zeros((4, n), np.float32)
    v[2, genes["conflict"]] = 3.0
    table = ch.gene_strengths(v, genes)
    assert table.shape == (4, 24) and table[2, NAMES.index("conflict")] == 3.0 and table.sum() == 3.0


def test_probes_are_never_tuned_on():
    assert len(PROBES) == 30 and len(set(PROBES)) == 30
    assert not set(PROBES) & set(OBS + TRAIN + HOLDOUT)
    assert not set(PROBES) & set(OBS_LINES + TRAIN_LINES + HOLDOUT_LINES) and len(OBS_LINES) == 32
    assert len(set(OBS_LINES + TRAIN_LINES + HOLDOUT_LINES)) == 37


def test_founder_strength_is_the_gentlest_clear_level_that_still_acts():
    from village.genetics.founders import strength

    def p(band, scale, style, coherent=True):
        return {"band": band, "scale": scale, "style": style, "coherent": coherent}
    pts = [p("lower half", 0.4, 0.6), p("lower half", 0.6, 1.1, False), p("lower half", 0.7, 4.1), p("lower half", 0.8, 5.0), p("lower half", 0.9, 5.9, False),
           p("all", 0.5, 1.8), p("all", 0.7, 6.5), p("all", 0.9, 8.6), p("all", 1.0, 8.8, False)]
    pick = strength(pts)
    assert (pick["band"], pick["scale"], pick["top"]) == ("all", 0.7, 0.9)       # clear at 78% of the strongest coherent level
    faint = strength([p("all", 0.4, 1.0), p("all", 0.8, 2.5), p("all", 1.0, 3.2), p("all", 1.2, 9.0, False)])
    assert faint["scale"] == 1.0 and faint["share"] == 1.0                       # nothing clear: where it shows most
    low = strength([p("all", 0.4, 5.0), p("all", 1.0, 6.0)])
    assert low["scale"] == 1.0                                                   # not below 60% of the strongest coherent level
    assert strength([p("all", 0.5, 7.0, False)]) is None
