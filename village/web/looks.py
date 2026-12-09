"""What a villager looks like: body shape from its species, palette and features from its chromosome (section 9).

The chromosome is reduced to its gene table (the signed mean of each (depth band, theme) block) and that pattern is
projected onto a few fixed directions; each projection sets one feature. A child's gene table is built from its
parents' blocks, so its projections fall between theirs and it visibly takes after both. A villager with no bias has
no pattern and gets the species' default look.

The sprites themselves are drawn in the browser (static/sprites.js) from the numbers made here.
"""
import numpy as np

from ..shared_space.themes import NAMES

# Original designs: small round creatures that differ by ears, build and tail. One shape per species of the roster.
SHAPES = {
    "gemma": {"ears": "antenna", "build": "round", "tail": "none"},
    "bolt": {"ears": "pointy", "build": "small", "tail": "zigzag"},
    "ministral": {"ears": "cat", "build": "slim", "tail": "long"},
    "granite41": {"ears": "none", "build": "square", "tail": "none"},
    "wepocket": {"ears": "round", "build": "small", "tail": "puff"},
    "qwen-agent": {"ears": "long", "build": "tall", "tail": "none"},
    "qwen35": {"ears": "long", "build": "round", "tail": "puff"},
    "qwen-dist": {"ears": "floppy", "build": "tall", "tail": "long"},
    "s5": {"ears": "horn", "build": "slim", "tail": "none"},
    "neohorse": {"ears": "pointy", "build": "tall", "tail": "long"},
}
DEFAULT_SHAPE = {"ears": "round", "build": "round", "tail": "none"}
FEATURES = ("body_hue", "body_light", "belly", "accent_hue", "eyes", "cheeks", "mark", "size")
_rng = np.random.default_rng(20261)
_DIRS = _rng.standard_normal((len(FEATURES), 4 * len(NAMES)))
_DIRS /= np.linalg.norm(_DIRS, axis=1, keepdims=True)


def look(species, table=None):
    """The numbers a sprite is drawn from: the species' shape and eight features in 0..1."""
    out = {"species": species, **SHAPES.get(species, DEFAULT_SHAPE)}
    feats = np.full(len(FEATURES), 0.5)
    if table is not None:
        t = np.asarray(table, dtype=np.float64).ravel()
        n = np.linalg.norm(t)
        if n > 1e-12 and t.size == _DIRS.shape[1]:
            z = (_DIRS @ (t / n)) * np.sqrt(t.size)          # about standard normal for an unrelated pattern
            feats = 1.0 / (1.0 + np.exp(-1.6 * z))
    out.update({k: round(float(x), 3) for k, x in zip(FEATURES, feats)})
    return out
