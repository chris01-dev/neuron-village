"""The shared-space arithmetic on two made-up species whose activations are different linear views of the same hidden
causes (no GPU, no models): encoding a direction in one and decoding it in the other must find the corresponding
direction, and must not when the anchors are scrambled."""
import json

import numpy as np
import pytest
import torch

from village.shared_space import space
from village.shared_space.themes import NAMES, THEMES

A3 = 0.003   # a light ridge: the made-up species have little noise


def _species(key, mix, causes, sites, noise=0.05, seed=0):
    """A fake species: at every site its activation of an anchor is the anchor's hidden cause seen through `mix`."""
    rng = np.random.default_rng(seed)
    raw = np.stack([causes @ mix + noise * rng.standard_normal((len(causes), mix.shape[1])) + 3.0 for _ in range(sites)], 1)
    np.save(space.path_for(key), raw.astype(np.float16))
    with open(space.path_for(key) + ".json", "w", encoding="utf-8") as f:
        json.dump({"species": key, "sites": sites, "hidden": mix.shape[1], "anchors": len(causes), "resid_p50": [1.0] * sites}, f)
    return space.Side(key, dev="cpu")


@pytest.fixture
def two(tmp_path, monkeypatch):
    monkeypatch.setattr(space, "CACHE", str(tmp_path))
    rng = np.random.default_rng(1)
    causes = rng.standard_normal((400, 24))                 # what each anchor "means"
    a = _species("a", rng.standard_normal((24, 48)), causes, sites=16, seed=2)
    b = _species("b", rng.standard_normal((24, 64)), causes, sites=20, seed=3)   # another width and depth
    return a, b


def test_split_is_disjoint_and_complete():
    fit, choose, report = space.split(100)
    assert len(fit) == 80 and len(choose) == 10 and len(report) == 10
    assert sorted(np.concatenate([fit, choose, report]).tolist()) == list(range(100))


def test_mix_coordinates_translate_between_any_linear_views(two):
    a, b = two
    cos, top1 = space.translate_quality(a, b, 6, 8, a.report, "mix", A3)
    assert cos > 0.9 and top1 > 0.9          # held-out directions land on their counterparts in the other species


def test_profile_coordinates_are_exact_only_at_home(two):
    a, b = two
    home, _ = space.translate_quality(a, a, 6, 6, a.report, "profile", A3)
    abroad, _ = space.translate_quality(a, b, 6, 8, a.report, "profile", A3)
    mix, _ = space.translate_quality(a, b, 6, 8, a.report, "mix", A3)
    assert home > 0.9                         # a direction survives encode and decode in its own species
    assert abroad < mix                       # across two spaces that are not rotations of each other it does worse


def test_scrambled_anchors_translate_nothing(two):
    a, b = two
    raw = np.load(space.path_for("b"))
    np.save(space.path_for("c"), raw[np.random.default_rng(0).permutation(len(raw))])   # same rows, wrong anchors
    with open(space.path_for("c") + ".json", "w", encoding="utf-8") as f:
        json.dump({"species": "c", "sites": 20, "hidden": 64, "anchors": len(raw), "resid_p50": [1.0] * 20}, f)
    cos, top1 = space.translate_quality(a, space.Side("c", dev="cpu"), 6, 8, a.report, "mix", A3)
    assert abs(cos) < 0.3 and top1 < 0.2


def test_sites_are_matched_within_the_depth_window(two):
    a, b = two
    m = space.match_sites(a, b, "mix", A3)
    assert set(m) == set(range(space.SKIP_FIRST, a.S - space.SKIP_LAST))
    for s, (t, cos) in m.items():
        assert abs((t + 0.5) / b.S - (s + 0.5) / a.S) <= space.WINDOW and cos > 0.8


def test_chromosome_goes_home_and_abroad(two):
    a, b = two
    a.alpha = b.alpha = A3
    vecs = torch.zeros(a.S, a.H)
    for band in a.bands:                                      # one direction per depth band, the same at its sites
        v = a.A(band[0])[7] - a.A(band[0])[11]                # "more like anchor 7, less like anchor 11"
        for s in band:
            vecs[s] = v
    chrom = a.chromosome(vecs, "mix")
    assert chrom.shape == (space.BANDS, len(a.fit))
    home = a.express(chrom, "mix")
    s = a.bands[1][0]
    assert torch.nn.functional.cosine_similarity(home[s], vecs[s], dim=0) > 0.9
    abroad = b.express(chrom, "mix")                          # the same persona, as directions in the other species
    t = b.bands[1][0]
    want = b.A(t)[7] - b.A(t)[11]
    assert torch.nn.functional.cosine_similarity(abroad[t], want, dim=0) > 0.9
    assert float(abroad[0].abs().sum()) == 0.0                # nothing outside the bands


def test_bands_and_themes():
    assert [len(b) for b in space.bands_of(32)] == [7, 7, 6, 6] and space.bands_of(32)[0][0] == 2
    assert len(NAMES) == 24 and all(THEMES[t] for t in NAMES)
