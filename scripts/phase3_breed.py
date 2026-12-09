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
import numpy as np  # noqa: E402
import torch  # noqa: E402

from village.genetics import chromosome as ch  # noqa: E402
from village.genetics.birth import band_push, fit_budget, gestate, language_check, realize, resemblance  # noqa: E402
from village.genetics.probes import read_persona  # noqa: E402
from village.models.lm import LM  # noqa: E402
from village.models.orchestrator import Orchestrator  # noqa: E402
from village.shared_space import space  # noqa: E402
from village.steering.bias import Bias  # noqa: E402
from village.steering.judge import Judge  # noqa: E402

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
    say = lambda t: print(f"[{a_name}x{b_name}>{child_species}/{mode}] {t}", flush=True)   # noqa: E731
    gate = threading.RLock()
    A, B = parent(a_name, gate), parent(b_name, gate)
    orch = Orchestrator(gate, slots=4, ctx_per_slot=4096).start()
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
    if mode in ("nature", "both"):
        values, plan = ch.crossover(A["chrom"], B["chrom"], genes, rng)
        values, mutated = ch.mutate(values, genes, rng)
        share = ch.parent_share(plan)
        totals = [share * x + (1 - share) * y for x, y in zip(A["bands"], B["bands"])]
        doses, cos = realize(lm, side, side.express(values), totals)
        doses = fit_budget(lm, doses)
        bias.replace(doses, {"kind": "nature", "parents": [a_name, b_name], "share_a": round(share, 3), "mutated": len(mutated)})
        rep["nature"] = {"share_a": round(share, 3), "mutated_genes": len(mutated), "neurons": len(doses), "band_push": [round(x, 3) for x in totals],
                         "write_cosine": round(cos, 3), "push_sum": round(sum(lm.push_size(doses)), 3)}
        say(f"nature: {len(doses)} neurons, parent A supplies {share:.0%} of the genome, the pushes write along the asked directions at cosine {cos:.2f}")
        for p, tag in ((A, "a"), (B, "b")):   # a parent of the child's own species: its neurons can be crossed directly
            if p["species"] == child_species:
                other = B if p is A else A
                own_share = share if p is A else 1 - share
                part, _ = realize(lm, side, side.express(other["chrom"]), [(1 - own_share) * x for x in other["bands"]])
                direct = fit_budget(lm, {**part, **{k: d * own_share for k, d in p["bias"].doses.items()}})
                cands = {"chromosome": dict(bias.doses), "direct": direct}
                scores = {}
                for label, d in cands.items():
                    lm.set_bias(d)
                    r = resemblance(orch, read_persona(lm), A["replies"], B["replies"], plain, seed=seed)
                    scores[label] = r
                    say(f"candidate {label}: A {r['a']:.0%}, B {r['b']:.0%}, plain {r['plain']:.0%}")
                pick = max(scores, key=lambda k: (min(scores[k]["a"], scores[k]["b"]), -scores[k]["plain"]))
                rep["nature"]["candidates"] = scores
                rep["nature"]["picked"] = pick
                bias.replace(cands[pick], {"kind": "nature", "candidate": pick})
                break

    if mode == "nature":
        bias.apply(lm)
        child = read_persona(lm)
        res = resemblance(orch, child, A["replies"], B["replies"], plain, seed=seed)
        ok, _ = language_check(lm, judge)
        res.update(language_ok=ok)
        rep.update(final=res, delivered=bool(res["passed"] and ok), child_replies=child[:6])
        say(f"nature only: A {res['a']:.0%}, B {res['b']:.0%}, plain {res['plain']:.0%}, language {'ok' if ok else 'BROKEN'}")
    else:
        g = gestate(lm, orch, judge, bias, {"a": A["replies"], "b": B["replies"]}, plain, emit=say, seed=seed)
        rep.update(gestation=g["rounds"], final=g["final"], delivered=g["delivered"], child_replies=g["child_replies"])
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
