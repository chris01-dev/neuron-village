"""Phase 2, the shared space: every species reads the anchors, then every pair of species is translated.

    uv run python scripts/phase2_shared_space.py capture [keys]   # each species reads the anchors (one at a time)
    uv run python scripts/phase2_shared_space.py quality          # all pairs; needs no model, only the captures

quality measures, for every ordered pair of species and for both kinds of coordinates ("mix" and "profile", see
village/shared_space/space.py), on anchors that fitted nothing:

  sites      every usable site of the source matched to the site of the target it translates to best (chosen on one
             tenth of the anchors), then the translation scored on another tenth: mean cosine between a translated
             direction and the direction it should have become, and how often the right one is the nearest
             ("top-1"). Directions are differences between two held-out anchors' activations.
  chance     the same cosine against the wrong directions (what an uninformative map would score)
  persona    a whole persona-like field through the chromosome: "more excitement, less tiredness" (the difference of
             the two themes' held-out anchors at every site), encoded as a chromosome in the source (four depth
             bands), expressed in the target, and compared with the target's own field for the same two themes.

Results: bench/shared_space/quality.json, site_maps.json and report.md; one line in bench/history.jsonl.
"""
import json
import os
import sys
import time

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from village.models.adapters import FAMILIES  # noqa: E402
from village.models.registry import SPECIES  # noqa: E402
from village.shared_space import space  # noqa: E402

OUT = os.path.join("bench", "shared_space")
KINDS = ("mix", "profile")


def arch(key):
    """The architecture a species runs on: tunes of one base share it (and its sites and neurons)."""
    return {"qwen35": "Qwen3.5", "qwen35-block": "Qwen3.5", "gemma4": "Gemma 4", "mistral3": "Ministral 3",
            "granite4d": "Granite 4.1"}[SPECIES[key].family]


def capture(keys):
    from village.models.lm import LM
    for key in keys:
        t0 = time.time()
        lm = LM(key).load()
        shape = space.capture(lm)
        print(f"{key}: anchors read, {shape} in {time.time() - t0:.0f} s", flush=True)
        lm.unload()
        del lm
        torch.cuda.empty_cache()


def field(side, anchors, plus="excitement", minus="tiredness"):
    """A persona-like direction at every site: the mean of one theme's held-out anchors minus another's, [S, hidden]."""
    held = set(side.choose.tolist()) | set(side.report.tolist())
    a = [i for i, x in enumerate(anchors) if x["theme"] == plus and i in held]
    b = [i for i, x in enumerate(anchors) if x["theme"] == minus and i in held]
    out = torch.zeros(side.S, side.H, device=side.dev)
    for band in side.bands:
        for s in band:
            out[s] = side.A(s)[a].mean(0) - side.A(s)[b].mean(0)
    return out


def chance(src, dst, s, t, kind, alpha_src, alpha_dst):
    """The cosine a translated direction has with the wrong targets (mean off the diagonal)."""
    i, j = space._pairs(src.report)
    u = dst.decode(t, src.encode(s, src.A(s)[i] - src.A(s)[j], kind, alpha_src), kind, alpha_dst)
    y = dst.A(t)[i] - dst.A(t)[j]
    sim = torch.nn.functional.normalize(u, dim=1) @ torch.nn.functional.normalize(y, dim=1).T
    n = len(i)
    return float((sim.sum() - sim.diag().sum()) / (n * n - n))


def quality():
    keys = [k for k in SPECIES if os.path.exists(space.path_for(k))]
    anchors = space.load_anchors()
    sides = {k: space.Side(k) for k in keys}
    archs = sorted({arch(k) for k in keys})
    one = {a: next(k for k in keys if arch(k) == a) for a in archs}
    cross = [(one[a], one[b]) for a in archs for b in archs if a != b]
    sweep = {kind: space.alpha_sweep(sides, cross, kind) for kind in KINDS}
    alphas = {kind: max(sweep[kind], key=sweep[kind].get) for kind in KINDS}
    print("ridge strength, mean cosine across architectures:", sweep, "-> in use", alphas, flush=True)
    res, maps = {}, {}
    t0 = time.time()
    for a in keys:
        for b in keys:
            src, dst = sides[a], sides[b]
            row = {"same_architecture": arch(a) == arch(b), "same_species": a == b}
            for kind in KINDS:
                al = alphas[kind]
                m = space.match_sites(src, dst, kind, al)
                cos, top, ch = [], [], []
                for s, (t, _) in m.items():
                    c, p = space.translate_quality(src, dst, s, t, src.report, kind, al)
                    cos.append(c)
                    top.append(p)
                mid = sorted(m)[len(m) // 2]
                ch = chance(src, dst, mid, m[mid][0], kind, al, al)
                by_band = [round(float(np.mean([cos[sorted(m).index(s)] for s in band])), 3) for band in src.bands]
                # the persona field through the chromosome
                src.alpha = dst.alpha = al
                expressed = dst.express(src.chromosome(field(src, anchors), kind), kind)
                own = field(dst, anchors)
                pc = [float(torch.nn.functional.cosine_similarity(expressed[t], own[t], dim=0)) for band in dst.bands for t in band]
                row[kind] = {"cos": round(float(np.mean(cos)), 3), "top1": round(float(np.mean(top)), 3), "chance": round(ch, 3),
                             "by_band": by_band, "persona_cos": round(float(np.mean(pc)), 3),
                             "persona_by_band": [round(float(np.mean([pc[i] for i, t in enumerate([t for bd in dst.bands for t in bd]) if t in band])), 3)
                                                 for band in dst.bands]}
                if kind == space.KIND:
                    maps[f"{a}>{b}"] = {str(s): int(t) for s, (t, _) in m.items()}
            res[f"{a}>{b}"] = row
            print(f"{a:>10} > {b:<10} mix {row['mix']['cos']:.3f} (top1 {row['mix']['top1']:.2f}, persona {row['mix']['persona_cos']:.2f}) | "
                  f"profile {row['profile']['cos']:.3f} (top1 {row['profile']['top1']:.2f}, persona {row['profile']['persona_cos']:.2f})"
                  f"  [{time.time() - t0:.0f} s]", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "quality.json"), "w", encoding="utf-8") as f:
        json.dump({"alpha_sweep": sweep, "alphas": alphas, "pairs": res}, f, indent=1)
    with open(os.path.join(OUT, "site_maps.json"), "w", encoding="utf-8") as f:
        json.dump(maps, f)
    report(keys, res)


def report(keys, res):
    def group(pred, kind, field):
        v = [r[kind][field] for r in res.values() if pred(r)]
        return (round(float(np.mean(v)), 3), round(float(np.min(v)), 3), round(float(np.max(v)), 3)) if v else None

    groups = {"the same species (encode and decode at home)": lambda r: r["same_species"],
              "two species of one architecture": lambda r: r["same_architecture"] and not r["same_species"],
              "two architectures": lambda r: not r["same_architecture"]}
    lines = ["# Shared space: translation quality\n",
             "Written by scripts/phase2_shared_space.py. Cosine between a translated direction and the direction it should "
             "have become, on held-out anchors; mean (lowest, highest) over the pairs of each kind.\n",
             "| pairs | mix: sites | mix: persona through the chromosome | profile: sites | profile: persona through the chromosome |",
             "|---|---|---|---|---|"]
    summary = {}
    for name, pred in groups.items():
        cells = [group(pred, k, f) for k in KINDS for f in ("cos", "persona_cos")]
        summary[name] = {"mix": cells[0], "mix_persona": cells[1], "profile": cells[2], "profile_persona": cells[3]}
        lines.append(f"| {name} | " + " | ".join(f"{c[0]} ({c[1]}, {c[2]})" for c in cells) + " |")
    archs = sorted({arch(k) for k in keys})
    one = {a: next(k for k in keys if arch(k) == a) for a in archs}
    for kind in KINDS:
        lines += [f"\n## Across architectures, {kind} coordinates (one species of each; row = from, column = to)\n",
                  "| | " + " | ".join(f"{a} ({one[a]})" for a in archs) + " |", "|---|" + "---|" * len(archs)]
        for a in archs:
            lines.append(f"| {a} | " + " | ".join(f"{res[f'{one[a]}>{one[b]}'][kind]['cos']:.2f} / {res[f'{one[a]}>{one[b]}'][kind]['persona_cos']:.2f}"
                                                  for b in archs) + " |")
        lines.append("\n(sites / persona through the chromosome)")
    lines += ["\n## Every pair, " + space.KIND + " coordinates: sites cosine (top-1), by depth band\n",
              "| from > to | cosine | top-1 | chance | band 1 | band 2 | band 3 | band 4 | persona |", "|---|---|---|---|---|---|---|---|---|"]
    for pair, r in res.items():
        k = r[space.KIND]
        lines.append(f"| {pair} | {k['cos']} | {k['top1']} | {k['chance']} | " + " | ".join(str(x) for x in k["by_band"]) + f" | {k['persona_cos']} |")
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"phase": 2, "what": "shared space quality", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary}) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture(sys.argv[2:] or list(SPECIES))
    else:
        quality()
