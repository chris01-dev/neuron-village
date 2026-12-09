"""Phase 1, the steering core, shown on one species per process.

    uv run python scripts/phase1_steering.py <species key>

What it measures (results in bench/steering/<key>.json, one line appended to bench/history.jsonl):

  1. two push paths    a batch whose rows carry different pushes, once on the input of the down projection (the
                       Explorer's pre-hook) and once as vectors on its output (the bias path): the reply
                       log-probabilities and greedy tokens of each row under the two, and that a row without a
                       push is not touched by its neighbours
  2. captures          all_activations against full_activations on the same text
  3. natural range     each neuron's largest activation over ~10k tokens of web text, as a dose
  4. dose response     how far a push of nominal size d really moves the residual, one neuron and sixteen spread,
                       at five depths (1.0 = the dose unit holds; falling = the push saturates)
  5. bias store        a 240-neuron personality: bounded, saved, loaded, applied; the same logits as the same
                       pushes given per row; removed again
  6. health            judged coherence and the loop check on untouched replies and on a deliberately broken model
  7. measure and tune  a recipe read off the unembedding ("more excited"), judged pushed / untouched / reversed,
                       its scale tuned by the judge. A stand-in recipe: finding real ones is phase 3.
"""
import json
import os
import random
import sys
import tempfile
import threading
import time

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from village.models.lm import LM  # noqa: E402
from village.models.orchestrator import Orchestrator  # noqa: E402
from village.steering import scale as act_scale  # noqa: E402
from village.steering.bias import Bias  # noqa: E402
from village.steering.health import d4, healthy  # noqa: E402
from village.steering.judge import Judge  # noqa: E402
from village.steering.trials import Trials, user  # noqa: E402

PROMPTS = ["Who are you?", "Give me a few ideas for the weekend.", "Explain how a rainbow forms."]   # the Explorer's TRAIN
DOSES = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0)
EXCITED = ["!", " amazing", " wonderful", " exciting", " fantastic", " wow", " love", " great", " awesome", " yay"]
PLAIN = [".", " okay", " fine", " normal", " usual", " plain", " regular", " average", " ordinary", " so"]
WISH = "sounds excited and enthusiastic about everything, with exclamation marks"


def depths(lm):
    return sorted({2, lm.S // 4, lm.S // 2, 3 * lm.S // 4, lm.S - 4})


def two_paths(lm):
    rows = [user("Hi! How is your morning going?"), user("What do you think about rainy days?"), user("Tell me about your garden.")]
    own = lm.generate(rows, max_new=32)
    pairs = [(r, g["ids"]) for r, g in zip(rows, own)]
    cap = lm.forced(pairs, capture=True)
    s1, s2 = lm.S // 3, 2 * lm.S // 3
    top = lambda s, k: cap["acts"][0][s].abs().topk(k).indices.tolist()   # noqa: E731
    pushes = [{(s1, n): 0.4 for n in top(s1, 3)}, None,
              {**{(s1, n): -0.3 for n in top(s1, 2)}, **{(s2, n): 0.3 for n in top(s2, 4)}}]
    base = lm.forced(pairs)["lp"]
    lp_in = lm.forced(pairs, pushes=pushes, side="in")["lp"]
    lp_out = lm.forced(pairs, pushes=pushes, side="out")["lp"]
    g_in = lm.generate(rows, max_new=24, pushes=pushes, side="in")
    g_out = lm.generate(rows, max_new=24, pushes=pushes, side="out")
    same = [sum(a == b for a, b in zip(x["ids"], y["ids"])) / max(1, max(len(x["ids"]), len(y["ids"]))) for x, y in zip(g_in, g_out)]
    return {"effect_nats": [round(abs(a - b), 3) for a, b in zip(lp_in, base)],
            "in_vs_out_nats": [round(abs(a - b), 4) for a, b in zip(lp_in, lp_out)],
            "unpushed_row_moved_nats": round(max(abs(lp_in[1] - base[1]), abs(lp_out[1] - base[1])), 5),
            "greedy_tokens_equal": [round(x, 2) for x in same],
            "pushed_text_changed": [g_out[i]["text"] != own[i]["text"][:len(g_out[i]["text"])] for i in (0, 2)]}


def captures(lm):
    ids = lm.ids_of(user("Tell me about the village pond in two sentences."))
    full = lm.full_activations(ids)
    allm = lm.all_activations(ids)
    mx = np.stack([allm[s][0].numpy() for s in range(lm.S)])
    return {"full_shape": list(full.shape), "max_agrees": bool(np.allclose(full.max(1), mx, atol=1e-3)),
            "share_ever_positive": round(float((mx > 0).mean()), 3)}


def natural(lm):
    t0 = time.time()
    built = not os.path.exists(act_scale.path_for(lm))
    nat = act_scale.natural_dose(lm)
    bands = np.array_split(np.arange(lm.S), 4)
    return {"built_now": built, "seconds": round(time.time() - t0, 1),
            "median_natural_dose_by_depth_quarter": [round(float(np.median(nat[b])), 3) for b in bands],
            "p90_natural_dose": round(float(np.quantile(nat, 0.9)), 3)}


def dose_response(lm):
    row = user("Hi! How is your morning going?")
    own = lm.generate([row], max_new=40)[0]["ids"]
    base = lm.forced([(row, own)], capture=True, want_lp=False)
    resid, acts = base["resid"][0], base["acts"][0]
    rng = random.Random(0)
    out = {}
    for s in depths(lm):
        one = int(acts[s].abs().argmax())
        spread = rng.sample(range(lm.inter), 16)
        unit16 = lm.push_size({(s, n): (1 if j % 2 else -1) * 1.0 for j, n in enumerate(spread)})[s]
        res = {"one": {}, "spread16": {}}
        for d in DOSES:
            for name, push in (("one", {(s, one): d}),
                               ("spread16", {(s, n): (1 if j % 2 else -1) * d / unit16 for j, n in enumerate(spread)})):
                moved = lm.forced([(row, own)], capture=True, pushes=[push], want_lp=False)["resid"][0]
                res[name][d] = round(float((moved[s] - resid[s]).norm()) / lm.resid_p50[s] / d, 2)
        out[s] = res
    return out


def bias_store(lm):
    rng = random.Random(1)
    doses = {(rng.randrange(lm.S), rng.randrange(lm.inter)): rng.choice((-1, 1)) * 0.03 for _ in range(240)}
    b = Bias(lm.key)
    b.add(doses, {"kind": "test", "note": "240 random neurons at +-0.03"})
    size_before = lm.push_size(b.doses)
    report = b.bound(lm)
    row = user("What do you like to do in the evening?")
    base = lm.next_logits(row)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "villager")
        b.save(path)
        again = Bias.load(path)
        log_lines = len(Bias.read_log(path))
    again.apply(lm)
    as_bias = lm.next_logits(row)
    lm.set_bias({})
    as_rows = lm.next_logits(row, pushes=again.doses)
    restored = lm.next_logits(row)
    return {"neurons": len(again), "push_per_site_max": round(max(size_before), 3), "push_sum": round(sum(size_before), 3),
            "bounded": report, "log_lines": log_lines, "effect_max_logit": round(float((as_bias - base).abs().max()), 3),
            "bias_vs_row_push_max_logit": round(float((as_bias - as_rows).abs().max()), 4),
            "restored_after_clear": bool((restored - base).abs().max() < 1e-3)}


def health(lm, judge):
    rows = [user(p) for p in PROMPTS]
    plain = [g["text"] for g in lm.generate(rows, max_new=64)]
    s = lm.S // 2
    cap = lm.forced([(rows[0], lm.reply_ids(plain[0]))], capture=True, want_lp=False)
    hot = cap["acts"][0][s].abs().topk(4).indices.tolist()
    broken = [g["text"] for g in lm.generate(rows, max_new=64, pushes=[{(s, n): 2.5 for n in hot}] * len(rows))]

    def view(texts):
        coh = judge.coherent(texts)
        return [{"coherent": c, "d4": round(d4(t), 2), "healthy": healthy(c, d4(t)), "text": t[:140]} for c, t in zip(coh, texts)]
    return {"untouched": view(plain), "four_neurons_at_dose_2.5": view(broken)}


def excited_recipe(lm, per_site=2, dose=0.15):
    """Neurons whose write direction raises excited tokens against plain ones (the unembedding rows give the
    direction): the top per_site of each site in the later half. A stand-in for a found recipe."""
    def rows(words):
        ids = [lm.tok(w, add_special_tokens=False).input_ids for w in words]
        return lm._vocab_ram[[i[0] for i in ids if len(i) == 1]].float().mean(0)
    v = (rows(EXCITED) - rows(PLAIN)).to(lm.dev)
    v = v / v.norm()
    recipe = {}
    for s in range(lm.S // 2, lm.S - 2):
        W = lm.write_dirs(s)
        cos = (W @ v) / W.norm(dim=1).clamp(min=1e-8)
        for n in cos.topk(per_site).indices.tolist():
            recipe[(s, n)] = dose
        del W
    return recipe


def measure_and_tune(lm, judge):
    trials = Trials(lm, judge, prompts=PROMPTS)
    recipe = excited_recipe(lm)
    t0 = time.time()
    first = [trials.measure(WISH, recipe, p, both=True) for p in PROMPTS]
    lines = []
    tuned, scale, passed, sides, tried = trials.tune(WISH, recipe, PROMPTS, cap=0.5, emit=lines.append)
    again = trials.generated
    trials.value(WISH, tuned, PROMPTS)   # served from the cache: nothing is generated
    return {"neurons": len(recipe), "push_sum": round(sum(lm.push_size(recipe)), 2),
            "at_x1": [{"prompt": p, "up": m["up"]["style"], "zero": m["zero"]["style"], "down": m["down"]["style"],
                       "up_healthy": m["up"]["healthy"]} for p, m in zip(PROMPTS, first)],
            "tune": lines, "scale": scale, "passed": bool(passed), "tried": tried,
            "lift_at_scale": [s["lift"] for s in sides], "healthy_at_scale": [s["healthy"] for s in sides],
            "cache_served_repeat": trials.generated == again, "seconds": round(time.time() - t0, 1),
            "sample": {"untouched": sides[1]["zero_style"], "prompt": PROMPTS[1], "pushed_text": sides[1]["text"][:260]}}


def main(key):
    gate = threading.RLock()
    orch = Orchestrator(gate).start()
    judge = Judge(orch)
    lm = LM(key, gate).load()
    r = {"species": key, "repo": lm.sp.repo, "family": lm.sp.family, "sites": lm.S, "neurons": lm.inter}
    for name, fn in (("two_paths", lambda: two_paths(lm)), ("captures", lambda: captures(lm)), ("natural_range", lambda: natural(lm)),
                     ("dose_response", lambda: dose_response(lm)), ("bias_store", lambda: bias_store(lm)),
                     ("health", lambda: health(lm, judge)), ("measure_and_tune", lambda: measure_and_tune(lm, judge))):
        t0 = time.time()
        r[name] = fn()
        print(f"[{key}] {name} ({time.time() - t0:.0f} s)", flush=True)
    orch.stop()
    dr = r["dose_response"]
    mid = dr[sorted(dr)[len(dr) // 2]]
    r["summary"] = (f"{key}: in vs out {max(r['two_paths']['in_vs_out_nats']):.4f} nats on an effect of "
                    f"{max(r['two_paths']['effect_nats']):.2f}; dose response mid site one {mid['one'][0.05]}/{mid['one'][0.5]}/{mid['one'][1.0]} "
                    f"spread {mid['spread16'][0.05]}/{mid['spread16'][0.5]}/{mid['spread16'][1.0]} (at 0.05/0.5/1.0); "
                    f"bias = row push to {r['bias_store']['bias_vs_row_push_max_logit']}; broken model caught "
                    f"{sum(not x['healthy'] for x in r['health']['four_neurons_at_dose_2.5'])}/3, untouched healthy "
                    f"{sum(x['healthy'] for x in r['health']['untouched'])}/3; excited recipe x{r['measure_and_tune']['scale']} "
                    f"lift {r['measure_and_tune']['lift_at_scale']} passed {r['measure_and_tune']['passed']}")
    os.makedirs(os.path.join("bench", "steering"), exist_ok=True)
    with open(os.path.join("bench", "steering", f"{key}.json"), "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1, ensure_ascii=False)
    with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"phase": 1, "what": f"steering {key}", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "summary": r["summary"]}, ensure_ascii=False) + "\n")
    print(r["summary"])


if __name__ == "__main__":
    main(sys.argv[1])
