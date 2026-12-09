"""Each neuron's natural range: its largest positive and most negative activation over ordinary text (the Explorer's
build_act_scale / _act_scale_gpu), per species, cached on disk.

It is what "a big push" is measured against (a dose as a multiple of what the neuron ever does by itself) and what
the neuron viewer normalizes by, so that a neuron that always fires hard does not drown the ones that just woke up.

The text is the Explorer's source, HuggingFaceFW/fineweb-edu (educational web text, streamed), about 10,000 tokens
in 512-token pieces, position 0 left out (the attention sink has activations ordinary positions never reach).
"""
import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def path_for(lm):
    return os.path.join(ROOT, "data", "cache", "act_scale", f"{lm.key}.npz")


def build(lm, tokens=10000, seq=512, seed=0):
    """Measures and saves the range of every neuron of every site: pos [S, inter], neg [S, inter]."""
    from datasets import load_dataset
    pos = np.zeros((lm.S, lm.inter), np.float32)
    neg = np.zeros((lm.S, lm.inter), np.float32)
    buf, seen = [], 0
    eos = min(lm.stop_ids)
    for d in load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True).shuffle(seed=seed):
        buf += lm.tok(d["text"], add_special_tokens=False).input_ids + [eos]
        while len(buf) >= seq and seen < tokens:
            chunk, buf = buf[:seq], buf[seq:]
            for s, (mx, _, mn, _) in lm.all_activations(chunk, skip_first=True).items():
                pos[s] = np.maximum(pos[s], mx.numpy())
                neg[s] = np.minimum(neg[s], mn.numpy())
            seen += seq
        if seen >= tokens:
            break
    path = path_for(lm)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + ".tmp.npz", pos=pos, neg=neg, tokens=seen)
    os.replace(path + ".tmp.npz", path)
    return path


def load(lm, build_missing=True):
    """(pos, neg) [S, inter] numpy, floored as the Explorer does: a side the neuron barely reaches counts as at least
    a tenth of its other side. None when the file is missing and build_missing is off."""
    path = path_for(lm)
    if not os.path.exists(path):
        if not build_missing:
            return None
        build(lm)
    sc = np.load(path)
    if sc["pos"].shape != (lm.S, lm.inter):
        raise RuntimeError(f"{path} was measured on another model ({sc['pos'].shape} against {(lm.S, lm.inter)})")
    pos = np.maximum(sc["pos"], np.maximum(0.1 * -sc["neg"], 1e-3))
    neg = np.minimum(sc["neg"], np.minimum(-0.1 * sc["pos"], -1e-3))
    return pos, neg


def inverse_gpu(lm):
    """(1 / pos, 1 / -neg) [S, inter] float32 on the device: a * inv_pos for a >= 0, a * inv_neg for a < 0 is the
    activation as a share of the neuron's own range (the viewer's signed score)."""
    pos, neg = load(lm)
    return tuple(torch.tensor(1.0 / x, dtype=torch.float32, device=lm.dev) for x in (pos, -neg))


def natural_dose(lm):
    """The natural range in dose units, [S, inter]: how large a dose the neuron's own strongest positive activation
    amounts to. The Explorer measured 0.02-0.15 on Qwen3.5-4B: no recipe of a few dozen neurons stays inside it."""
    pos, _ = load(lm)
    unit = torch.stack(lm.unit).cpu().numpy()
    return pos / unit
