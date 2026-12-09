"""How much manner in the spoken line costs how much of the villager's acting, by strength and by depth.

    uv run python scripts/phase3_tradeoff.py <founder name> [species]

One observation of the learner against written targets in the village setting (world.spoken), then recipes built
from the same statistics in different depth bands (all usable sites, the upper half, the upper third, the lower
half), each at several scales. For each: the judged style of five spoken lines, and how the villager then acts on
the twelve situations from scratch (valid and fitting calls, three samples each).
Results: bench/founders/tradeoff_<name>.json.
"""
import json
import os
import sys
import threading

sys.path.insert(0, ".")

from village.genetics.founders import load_config, written_targets
from village.models.lm import LM
from village.models.orchestrator import Orchestrator
from village.steering.imitate import Imitation, Options
from village.steering.judge import Judge
from village.steering.trials import scaled
from village.world.spoken import Spoken, tool_check


def main(name, species=None, only_grow=False):
    f = next(x for x in load_config()["founders"] if x["name"] == name)
    key = species or f["species"]
    gate = threading.RLock()
    orch = Orchestrator(gate, slots=4, ctx_per_slot=4096).start()
    judge = Judge(orch)
    lm = LM(key, gate).load()
    frame = Spoken()
    im = Imitation(lm, judge, written_targets(orch, f["seed"], frame.obs), wish=f["seed"], banned=(f["seed"],),
                   options=Options(attribution=False), frame=frame, emit=print)
    im.observe()
    st = im.stats()
    S = lm.S
    bands = {"all": (2, S - 5), "upper half": (S // 2, S - 5), "upper third": (2 * S // 3, S - 5), "lower half": (2, S // 2 - 1)}
    prompts = im.train + im.holdout
    plain = tool_check(lm, n=3)
    rep = {"name": name, "species": key, "plain": {k: plain[k] for k in ("valid_rate", "fitting_rate")}, "rows": []}
    print(f"plain: valid {plain['valid_rate']}, fitting {plain['fitting_rate']}", flush=True)
    for label, band in ({} if only_grow else bands).items():
        for balanced in (True, False):
            cands = im.candidates(st, "carry", band=band)
            was = st["harm"]
            if not balanced:
                st["harm"] = None
                cands = im.candidates(st, "carry", band=band)
            base = im.recipe(st, cands, 32, 2.0)
            st["harm"] = was
            if not base:
                continue
            for scale in (0.5, 0.75, 1.0, 1.5):
                r = scaled(base, scale, 0.5)
                im.trials.fill([(r, p, im.trials.tokens) for p in prompts])
                sides = [im.trials.measure(f["seed"], r, p)["up"] for p in prompts]
                style = sum(s["style"] for s in sides) / len(sides)
                well = all(s["healthy"] for s in sides)
                t = tool_check(lm, r, n=3)
                keep = im.keeps([r])[0]
                row = {"band": label, "balanced": balanced, "scale": scale, "neurons": len(r), "push": round(sum(lm.push_size(r)), 3),
                       "style": round(style, 2), "lines_healthy": well, "valid": t["valid_rate"], "fitting": t["fitting_rate"], "keep": round(keep, 2),
                       "tools": t["tools"], "said": sides[0]["text"][:140]}
                rep["rows"].append(row)
                print(f"{label:11s} {'balanced' if balanced else 'as found':8s} x{scale}: {len(r)} neurons, push {row['push']}, style {style:.2f}"
                      f"{'' if well else ' (a line broke)'}, valid {t['valid_rate']:.2f}, fitting {t['fitting_rate']:.2f}, keep {keep:+.2f} | "
                      f"{ascii(sides[0]['text'][:80])}", flush=True)
    # the continuation: from the gentlest balanced recipe of the lower half, grown with the actions held in place
    cands = im.candidates(st, "carry", band=bands["lower half"])
    start = scaled(im.recipe(st, cands, 32, 2.0), 0.6, 0.5)
    for i, r in enumerate(im.grow(start, steps=8)):
        im.trials.fill([(r, p, im.trials.tokens) for p in prompts])
        sides = [im.trials.measure(f["seed"], r, p)["up"] for p in prompts]
        style = sum(s["style"] for s in sides) / len(sides)
        t = tool_check(lm, r, n=3)
        keep = im.keeps([r])[0]
        row = {"band": "lower half", "grown": i + 1, "neurons": len(r), "push": round(sum(lm.push_size(r)), 3), "style": round(style, 2),
               "lines_healthy": all(s["healthy"] for s in sides), "valid": t["valid_rate"], "fitting": t["fitting_rate"], "keep": round(keep, 2),
               "said": sides[0]["text"][:140]}
        rep["rows"].append(row)
        print(f"grown step {i + 1}: {len(r)} neurons, push {row['push']}, style {style:.2f}{'' if row['lines_healthy'] else ' (a line broke)'}, "
              f"valid {t['valid_rate']:.2f}, fitting {t['fitting_rate']:.2f}, keep {keep:+.2f} | {ascii(sides[0]['text'][:80])}", flush=True)
    os.makedirs(os.path.join("bench", "founders"), exist_ok=True)
    with open(os.path.join("bench", "founders", f"tradeoff_{name}.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1, ensure_ascii=False)
    orch.stop()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None, len(sys.argv) > 3)
