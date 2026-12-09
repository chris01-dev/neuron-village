"""Phase 3, breeding outside the village: two seeded founders have a child in a chosen species, and the family
resemblance test says whether the child takes after both.

    uv run python scripts/phase3_breed.py <parent A> <parent B> <child species> [nature|nurture|both] [seed]

Parents are names under data/founders (phase3_founders.py). The three modes are the three arms of the inheritance
experiment (section 10): "nature" = the crossed chromosome realized as neuron pushes and nothing else; "nurture" =
a blank child that only imitates its parents' replies; "both" (default) = birth as the village does it.

Results: bench/breeding/<A>x<B>_<child>_<mode>.json, the child's bias under data/children/, one line in
bench/history.jsonl.
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, ".")
import numpy as np
import torch

from village.genetics import chromosome as ch
from village.genetics.birth import band_push, gestate, lineup, nature, resemblance
from village.genetics.probes import read_persona
from village.models.lm import LM
from village.models.orchestrator import Orchestrator
from village.shared_space import space
from village.steering.bias import Bias
from village.steering.judge import Judge

FOUNDERS, CHILDREN, BENCH = os.path.join("data", "founders"), os.path.join("data", "children"), os.path.join("bench", "breeding")


def parent(name, gate):
    """A parent as birth sees it: its species, bias, chromosome, push per depth band, and its replies to the probes.
    The chromosome needs the parent's own model once (to turn its neurons into directions); it is cached."""
    path = os.path.join(FOUNDERS, name)
    bias = Bias.load(path)
    with open(path + ".probes.json", encoding="utf-8") as f:
        probes = json.load(f)
    side = space.Side(bias.species)
    cache = path + ".chrom.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        chrom, bands = z["chrom"], z["bands"].tolist()
    else:
        lm = LM(bias.species, gate).load()
        chrom = side.chromosome(lm.bias_vectors(bias.doses)).cpu().numpy()
        bands = band_push(lm, side, bias.doses)
        np.savez(cache, chrom=chrom, bands=np.array(bands))
        lm.unload()
        del lm
        torch.cuda.empty_cache()
    return {"name": name, "species": bias.species, "bias": bias, "chrom": chrom, "bands": bands,
            "replies": [tuple(x) for x in probes["replies"]], "plain": [tuple(x) for x in probes["plain"]]}


def main(a_name, b_name, child_species, mode="both", seed=0):
    os.makedirs(CHILDREN, exist_ok=True)
    os.makedirs(BENCH, exist_ok=True)
    say = lambda t: print(f"[{a_name}x{b_name}>{child_species}/{mode}] {t}", flush=True)
    gate = threading.RLock()
    A, B = parent(a_name, gate), parent(b_name, gate)
    orch = Orchestrator(gate, slots=2, ctx_per_slot=4096).start()   # two slots: the backward passes of nurture need the room
    judge = Judge(orch)
    lm = LM(child_species, gate).load()
    side = space.Side(child_species)
    plain = read_persona(lm)
    rng = np.random.default_rng(seed)
    anchors = space.load_anchors()
    genes = ch.gene_index([x["theme"] for x in anchors], side.fit)
    rep = {"parents": [a_name, b_name], "parent_species": [A["species"], B["species"]], "child_species": child_species,
           "mode": mode, "seed": seed}
    t0 = time.time()

    # what the test says about a child that inherited nothing: the plain species against these two parents
    rep["blank_child"] = resemblance(orch, plain, A["replies"], B["replies"], plain, seed=seed)
    say(f"a blank child would score: A {rep['blank_child']['a']:.0%}, B {rep['blank_child']['b']:.0%}, plain {rep['blank_child']['plain']:.0%}")

    bias = Bias(child_species, meta={"parents": [a_name, b_name], "mode": mode})
    cands = []
    if mode in ("nature", "both"):
        cands, info = nature(lm, side, genes, {"species": A["species"], "doses": A["bias"].doses, "chrom": A["chrom"], "bands": A["bands"]},
                             {"species": B["species"], "doses": B["bias"].doses, "chrom": B["chrom"], "bands": B["bands"]}, rng)
        rep["nature"] = {k: x for k, x in info.items() if k != "values"}
        rep["nature"]["candidates"] = [c["label"] for c in cands]
        say(f"nature: parent A supplies {info['share_a']:.0%} of the genome; {info['neurons']} neurons; the pushes write along the asked "
            f"directions at cosine {info['write_cosine']}; candidates: {', '.join(c['label'] for c in cands)}")
    # nature only = step 3 and nothing else (the candidates are tested, none is changed); nurture only = a blank child
    g = gestate(lm, orch, judge, bias, {"a": A["replies"], "b": B["replies"]}, plain, candidates=cands,
                budget_s=0.0 if mode == "nature" else 600.0, emit=say, seed=seed, nurture=mode != "nature")
    rep.update(gestation=g["rounds"], final=g["final"], delivered=g["delivered"], child_replies=g["child_replies"],
               candidate=g.get("candidate"), weights=g["weights"], gestation_seconds=g["seconds"])
    # the control: the same blind question with five speakers to choose from: both parents, two villagers who are not
    # the child's parents (and were not seeded like either parent), and the plain species. What the unrelated two
    # get is what "resembles" is worth where there is no relation.
    def origin(n):
        return Bias.load(os.path.join(FOUNDERS, n)).meta.get("origin")
    taken = {origin(a_name), origin(b_name)}
    others = sorted(f[:-len(".probes.json")] for f in os.listdir(FOUNDERS) if f.endswith(".probes.json"))
    others = [n for n in others if n not in (a_name, b_name) and origin(n) not in taken]
    others = (others[seed % max(1, len(others)):] + others)[:2]
    if len(others) == 2:
        unrelated = []
        for n in others:
            with open(os.path.join(FOUNDERS, n + ".probes.json"), encoding="utf-8") as f:
                unrelated.append([tuple(x) for x in json.load(f)["replies"]])
        bias.apply(lm)
        c = lineup(orch, read_persona(lm), {"a": A["replies"], "b": B["replies"], "c": unrelated[0], "d": unrelated[1], "plain": plain}, seed=seed)
        rep["control"] = {"unrelated": others, "parent_a": c["a"], "parent_b": c["b"], "unrelated_1": c["c"], "unrelated_2": c["d"], "plain": c["plain"]}
        say(f"control, five to choose from: parents {c['a']:.0%} / {c['b']:.0%}, the unrelated {others[0]} {c['c']:.0%} and {others[1]} {c['d']:.0%}, "
            f"plain {c['plain']:.0%}")
    rep["seconds"] = round(time.time() - t0, 1)
    rep["parent_samples"] = {"a": A["replies"][:3], "b": B["replies"][:3], "plain": plain[:3]}
    name = f"{a_name}x{b_name}_{child_species}_{mode}" + (f"_s{seed}" if seed else "")
    bias.meta["delivered"] = rep["delivered"]
    bias.save(os.path.join(CHILDREN, name))
    with open(os.path.join(BENCH, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    summary = (f"{a_name} ({A['species']}) x {b_name} ({B['species']}) -> {child_species}, {mode}: A {rep['final']['a']:.0%}, "
               f"B {rep['final']['b']:.0%}, plain {rep['final']['plain']:.0%}, {'DELIVERED' if rep['delivered'] else 'not delivered'} "
               f"(blank child: {rep['blank_child']['a']:.0%}/{rep['blank_child']['b']:.0%}/{rep['blank_child']['plain']:.0%}), {rep['seconds']} s")
    with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"phase": 3, "what": f"breeding {name}", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary}, ensure_ascii=False) + "\n")
    print(summary, flush=True)
    orch.stop()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "both", int(sys.argv[5]) if len(sys.argv) > 5 else 0)
