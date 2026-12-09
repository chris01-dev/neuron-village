"""Phase 8: the experiments of section 10 that do not need a running village.

    uv run python scripts/phase8_experiments.py translation      a founder's persona translated into every other species
    uv run python scripts/phase8_experiments.py rulecheck        with no bias, two villagers of one species are the same
    uv run python scripts/phase8_experiments.py inheritance      the table over all births under bench/breeding

translation  the behaviour test of the shared space: a founder's bias is written as its chromosome, expressed in
             another species and realized as neuron pushes there (nothing else: no imitation, no tuning). Blind, the
             judge then says whether a reply of the second model sounds like the founder, like another founder, or
             like the plain second species. Next to it, the held-out translation quality of that species pair (phase 2).
rulecheck    rule 1 seen from the outside: two villagers of one species with all biases removed, under different
             names, should be indistinguishable. The judge sees samples of both and has to say whose reply a new one
             is: at chance (50%) it cannot. For scale, the same test between the plain species and its founder.
inheritance  nature only, nurture only, both: how often the blind judge picks each parent, the plain species, and,
             as the control, two villagers who are not the child's parents.

Results: bench/experiments/*.json and *.md, one line each in bench/history.jsonl.
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import torch

from village.genetics.birth import band_push, fit_budget, realize, resemblance
from village.genetics.founders import load_config, tell_apart_by_voice
from village.genetics.probes import read_persona
from village.models.lm import LM, TOOL_TEMP, TOOL_TOP_P
from village.models.orchestrator import Orchestrator
from village.shared_space import space
from village.steering.bias import Bias
from village.steering.health import language_check
from village.steering.judge import Judge

OUT, FOUNDERS = os.path.join("bench", "experiments"), os.path.join("data", "founders")


def history(what, summary):
    with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"phase": 8, "what": what, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary}, ensure_ascii=False) + "\n")
    print(summary, flush=True)


def founders():
    return [f for f in load_config()["founders"] if os.path.exists(os.path.join(FOUNDERS, f["name"] + ".json"))]


def chromosome(name, gate):
    """A founder's chromosome and push per depth band (computed once with its own model, then cached)."""
    import numpy as np
    path = os.path.join(FOUNDERS, name)
    if not os.path.exists(path + ".chrom.npz"):
        bias = Bias.load(path)
        lm, side = LM(bias.species, gate).load(), space.Side(bias.species)
        np.savez(path + ".chrom.npz", chrom=side.chromosome(lm.bias_vectors(bias.doses)).cpu().numpy(), bands=np.array(band_push(lm, side, bias.doses)))
        lm.unload()
        del lm, side
        torch.cuda.empty_cache()
    z = np.load(path + ".chrom.npz")
    return z["chrom"], z["bands"].tolist()


def replies(name):
    with open(os.path.join(FOUNDERS, name + ".probes.json"), encoding="utf-8") as f:
        return [tuple(x) for x in json.load(f)["replies"]]


def translation():
    os.makedirs(OUT, exist_ok=True)
    gate = threading.RLock()
    fs = founders()
    chroms = {f["name"]: chromosome(f["name"], gate) for f in fs}
    orch = Orchestrator(gate, slots=4, ctx_per_slot=4096).start()
    judge = Judge(orch)
    quality = {}
    qpath = os.path.join("bench", "shared_space", "quality.json")
    if os.path.exists(qpath):
        with open(qpath, encoding="utf-8") as f:
            q = json.load(f)
        for key, row in q.get("pairs", {}).items():
            src, dst = key.split(">")
            quality[(src, dst)] = row.get("mix", {}).get("cos")
    rows = []
    for target in dict.fromkeys(f["species"] for f in fs):
        lm, side = LM(target, gate).load(), space.Side(target)
        plain = read_persona(lm)
        for i, f in enumerate(fs):
            if f["species"] == target:
                continue
            other = next(g for g in fs[i + 1:] + fs[:i] if g["name"] != f["name"])     # another founder, as the wrong answer
            chrom, bands = chroms[f["name"]]
            doses, cos = realize(lm, side, side.express(chrom), bands)
            doses = fit_budget(lm, doses)
            lm.set_bias(doses)
            said = read_persona(lm)
            res = resemblance(orch, said, replies(f["name"]), replies(other["name"]), plain)
            ok, _ = language_check(lm, judge)
            row = {"founder": f["name"], "from": f["species"], "to": target, "same_persona": res["a"], "another_founder": res["b"],
                   "plain_species": res["plain"], "language_ok": ok, "neurons": len(doses), "write_cosine": round(cos, 3),
                   "held_out_cosine": quality.get((f["species"], target)), "wrong_answer_was": other["name"], "sample": said[0][1][:200]}
            rows.append(row)
            print(f"{f['name']} ({f['species']}) -> {target}: same persona {res['a']:.0%}, another founder {res['b']:.0%}, plain {res['plain']:.0%}, "
                  f"language {'ok' if ok else 'BROKEN'}", flush=True)
        lm.set_bias({})
        lm.unload()
        del lm, side
        torch.cuda.empty_cache()
    orch.stop()
    mean = sum(r["same_persona"] for r in rows) / max(1, len(rows))
    clear = sum(r["same_persona"] >= 0.5 for r in rows)
    with open(os.path.join(OUT, "translation.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "mean_same_persona": round(mean, 3), "clear": clear, "of": len(rows)}, f, indent=1, ensure_ascii=False)
    names, species = [f["name"] for f in fs], list(dict.fromkeys(f["species"] for f in fs))
    cell = {(r["founder"], r["to"]): r for r in rows}
    md = ["# Translation: a founder's persona in another species", "",
          ("Share of the second model's replies the blind judge says sound like the founder (against another founder and the plain second species). "
          "Nothing but the chromosome crossed over: no imitation, no tuning. `x` = language check failed."), "",
          "| founder (its species) | " + " | ".join(species) + " |", "|---|" + "---|" * len(species)]
    for f in fs:
        md.append(f"| {f['name']} ({f['species']}) | " + " | ".join(
            "home" if f["species"] == t else (f"{cell[(f['name'], t)]['same_persona']:.0%}" + ("" if cell[(f['name'], t)]["language_ok"] else " x")) for t in species) + " |")
    md += ["", f"Mean {mean:.0%}; in {clear} of {len(rows)} translations the judge picked the founder for at least half the replies. Founders: {', '.join(names)}."]
    with open(os.path.join(OUT, "translation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    history("translation behaviour test", f"translation: mean share judged as the founder {mean:.0%} over {len(rows)} founder-species pairs; "
            f"{clear} of {len(rows)} at 50% or more; language ok in {sum(r['language_ok'] for r in rows)}")


def rulecheck():
    os.makedirs(OUT, exist_ok=True)
    gate = threading.RLock()
    orch = Orchestrator(gate, slots=4, ctx_per_slot=4096).start()
    rows = []
    for f in founders():
        lm = LM(f["species"], gate).load()
        sets = []
        for seed in (11, 12):     # two villagers with no bias: the same model, sampled as in the village
            lm.set_bias({})
            sets.append(("", read_persona(lm, sample=(TOOL_TEMP, TOOL_TOP_P), seed=seed)))
        same = tell_apart_by_voice(orch, sets)
        Bias.load(os.path.join(FOUNDERS, f["name"])).apply(lm)
        biased = ("", read_persona(lm, sample=(TOOL_TEMP, TOOL_TOP_P), seed=13))
        diff = tell_apart_by_voice(orch, [sets[0], biased])
        rows.append({"species": f["species"], "two_plain_told_apart": same["accuracy"], "plain_and_founder_told_apart": diff["accuracy"], "founder": f["name"]})
        print(f"{f['species']}: two plain villagers told apart {same['accuracy']:.0%} (chance 50%); plain against {f['name']} {diff['accuracy']:.0%}", flush=True)
        lm.set_bias({})
        lm.unload()
        del lm
        torch.cuda.empty_cache()
    orch.stop()
    mean = sum(r["two_plain_told_apart"] for r in rows) / max(1, len(rows))
    with open(os.path.join(OUT, "rulecheck.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "mean_two_plain": round(mean, 3), "chance": 0.5}, f, indent=1)
    history("rule check", f"rule check: two bias-free villagers of one species are told apart {mean:.0%} of the time (chance 50%); "
            f"plain against its founder {sum(r['plain_and_founder_told_apart'] for r in rows) / max(1, len(rows)):.0%}; per species: "
            + ", ".join(f"{r['species']} {r['two_plain_told_apart']:.0%}/{r['plain_and_founder_told_apart']:.0%}" for r in rows))


def inheritance():
    os.makedirs(OUT, exist_ok=True)
    folder, rows = os.path.join("bench", "breeding"), []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json") or "adaptive-rule" in name:
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            r = json.load(f)
        if r["parents"][0] == r["parents"][1] or "final" not in r:
            continue                      # single-parent translations are the translation test's business
        a, b = r["parent_species"]
        kind = "same species" if a == b == r["child_species"] else "child in a parent's species" if r["child_species"] in (a, b) else "child in a third species"
        rows.append({"pair": " x ".join(r["parents"]), "species": f"{a} x {b} -> {r['child_species']}", "kind": kind, "mode": r["mode"],
                     "a": r["final"]["a"], "b": r["final"]["b"], "plain": r["final"]["plain"], "held": r["final"].get("held"),
                     "language_ok": r["final"].get("language_ok"), "delivered": r["delivered"], "control": r.get("control"),
                     "seconds": r.get("gestation_seconds", r.get("seconds")), "candidate": r.get("candidate")})
    by = {}
    for r in rows:
        by.setdefault(r["mode"], []).append(r)
    summary = {}
    for mode, rs in by.items():
        ctl = [r["control"] for r in rs if r.get("control") and "parent_a" in r["control"]]
        summary[mode] = {"births": len(rs), "passed": sum(r["delivered"] for r in rs), "parent_a": round(sum(r["a"] for r in rs) / len(rs), 3),
                         "parent_b": round(sum(r["b"] for r in rs) / len(rs), 3), "plain": round(sum(r["plain"] for r in rs) / len(rs), 3),
                         "weaker_parent": round(sum(min(r["a"], r["b"]) for r in rs) / len(rs), 3),
                         "lineup_parents": round(sum(c["parent_a"] + c["parent_b"] for c in ctl) / len(ctl), 3) if ctl else None,
                         "lineup_unrelated": round(sum(c["unrelated_1"] + c["unrelated_2"] for c in ctl) / len(ctl), 3) if ctl else None,
                         "cross_species_passed": f"{sum(r['delivered'] for r in rs if r['kind'] != 'same species')}/{sum(r['kind'] != 'same species' for r in rs)}"}
    with open(os.path.join(OUT, "inheritance.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "by_mode": summary}, f, indent=1, ensure_ascii=False)
    md = ["# Inheritance: how often the blind judge picks each parent", "",
          ("Per birth, the share of the child's thirty probe replies judged to sound most like parent A, parent B or the plain child species. "
          "A child passes with both parents at 25% or more, the plain species at 40% or less, and healthy language. "
          "Control: a five-way line-up, where the judge chooses among both parents, two villagers who are not the child's parents, and the plain species."), "",
          "| parents | species | mode | A | B | plain | held-out A/B/plain | five-way line-up | passed | s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["pair"], r["species"], r["mode"])):
        h, c = r["held"], r["control"] if r["control"] and "parent_a" in r["control"] else None
        md.append(f"| {r['pair']} | {r['species']} | {r['mode']} | {r['a']:.0%} | {r['b']:.0%} | {r['plain']:.0%} | "
                  + (f"{h['a']:.0%}/{h['b']:.0%}/{h['plain']:.0%}" if h else "") + " | "
                  + (f"parents {c['parent_a']:.0%}+{c['parent_b']:.0%}, unrelated {c['unrelated_1']:.0%}+{c['unrelated_2']:.0%} ({', '.join(c['unrelated'])}), plain {c['plain']:.0%}" if c else "") + f" | {'yes' if r['delivered'] else 'no'} | {r['seconds']} |")
    md += ["", "| mode | births | passed | parent A | parent B | weaker parent | plain | line-up: the two parents | line-up: the two unrelated | cross-species passed |", "|---|---|---|---|---|---|---|---|---|---|"]
    for mode in ("nature", "nurture", "both"):
        if mode in summary:
            s = summary[mode]
            md.append(f"| {mode} | {s['births']} | {s['passed']} | {s['parent_a']:.0%} | {s['parent_b']:.0%} | {s['weaker_parent']:.0%} | {s['plain']:.0%} | "
                      + (f"{s['lineup_parents']:.0%} | {s['lineup_unrelated']:.0%}" if s["lineup_parents"] is not None else " | ") + f" | {s['cross_species_passed']} |")
    with open(os.path.join(OUT, "inheritance.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    history("inheritance three ways", "inheritance: " + "; ".join(
        f"{m}: {s['passed']}/{s['births']} pass, parents {s['parent_a']:.0%}/{s['parent_b']:.0%}, plain {s['plain']:.0%}"
        + (f", five-way line-up: parents {s['lineup_parents']:.0%}, unrelated {s['lineup_unrelated']:.0%}" if s["lineup_parents"] is not None else "") for m, s in summary.items()))


def woc(generations=40, seeds=30):
    """GA alone against GA plus Wisdom of Crowds, on the operators only. A village generation costs about half an
    hour of GPU time, so the comparison the brief asks for (fitness per generation over many generations, with and
    without the consensus) was not run in the village. What can be run without it: the real founders' chromosomes,
    the real crossover, mutation, consensus and convergence guard, with fitness drawn at random each generation
    (nothing here knows how a villager lives). Same seeds for both arms. It shows what the consensus does to the
    diversity of the chromosomes and how often the guard has to step in, and nothing about fitness."""
    import numpy as np

    from village.genetics import chromosome as ch
    from village.shared_space.themes import NAMES
    os.makedirs(OUT, exist_ok=True)
    start = []
    for f in founders():
        path = os.path.join(FOUNDERS, f["name"] + ".chrom.npz")
        if os.path.exists(path):
            start.append(np.load(path)["chrom"])
    anchors = space.load_anchors()
    fit, _, _ = space.split(len(anchors))
    genes = ch.gene_index([a["theme"] for a in anchors], fit)
    rows = {}
    for arm in ("ga", "ga+woc"):
        conv, raised = np.zeros((seeds, generations + 1)), np.zeros(seeds)
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            pop = [ch.Chromosome(c.copy(), fitness=float(rng.random())) for c in start]
            conv[seed, 0] = ch.convergence(pop)
            for g in range(1, generations + 1):
                for c in pop:
                    c.fitness = float(rng.random())
                order = sorted(range(len(pop)), key=lambda i: -pop[i].fitness)
                a, b = rng.choice(order[:max(2, len(pop) // 2)], 2, replace=False)        # two of the fitter half
                rate = ch.mutation_rate(pop)
                raised[seed] += rate > ch.MUTATION_RATE
                values, _ = ch.crossover(pop[a].values, pop[b].values, genes, rng)
                values, _ = ch.mutate(values, genes, rng, rate=rate, consensus=ch.consensus(pop) if arm == "ga+woc" else None)
                loser = a if pop[a].fitness < pop[b].fitness else b                      # the child takes the less fit parent's place
                pop[loser] = ch.Chromosome(values)
                conv[seed, g] = ch.convergence(pop)
        rows[arm] = {"similarity_by_generation": {str(g): round(float(conv[:, g].mean()), 3) for g in (0, 5, 10, 20, generations)},
                     "generations_with_raised_mutation": round(float(raised.mean()), 1)}
    rep = {"founders": len(start), "genes": len(NAMES) * start[0].shape[0], "generations": generations, "seeds": seeds, "arms": rows,
           "note": "operators only: fitness is random, one birth a generation, the child replaces the less fit parent"}
    with open(os.path.join(OUT, "woc_operators.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    history("GA with and without the consensus (operators only)", "; ".join(
        f"{arm}: mean pairwise similarity {r['similarity_by_generation']}, raised mutation in {r['generations_with_raised_mutation']} of {generations} generations"
        for arm, r in rows.items()))


if __name__ == "__main__":
    {"translation": translation, "rulecheck": rulecheck, "inheritance": inheritance, "woc": woc}[sys.argv[1]]()
