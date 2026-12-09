"""Phase 3, founders: every founder of config/village.yaml is given its seed by imitation, then a blind judge is asked
to tell the six apart.

    uv run python scripts/phase3_founders.py seed [names]    # one founder at a time; saves data/founders/<name>
    uv run python scripts/phase3_founders.py one <name> <species> "<seed>"   # a founder outside the config
    uv run python scripts/phase3_founders.py apart           # the blind six-way check on the saved founders

Per founder: bench/founders/<name>.json (the whole report, the run's log, sample replies) and data/founders/<name>
(.json: the bias; .log.jsonl: its change log; .probes.json: its replies to the thirty probe prompts, its persona
as it acts). One line per run in bench/history.jsonl.
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, ".")
from village.genetics.founders import load_config, seed_founder, tell_apart, tell_apart_by_voice  # noqa: E402
from village.genetics.probes import read_persona  # noqa: E402
from village.models.lm import LM  # noqa: E402
from village.models.orchestrator import Orchestrator  # noqa: E402
from village.steering.bias import Bias  # noqa: E402
from village.steering.judge import Judge  # noqa: E402

DATA, BENCH = os.path.join("data", "founders"), os.path.join("bench", "founders")


def history(what, summary):
    with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"phase": 3, "what": what, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary}, ensure_ascii=False) + "\n")


def seed(names, extra=None):
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(BENCH, exist_ok=True)
    gate = threading.RLock()
    orch = Orchestrator(gate, slots=2, ctx_per_slot=4096).start()   # two slots: the backward passes need the room (see imitate.stats)
    judge = Judge(orch)
    for f in (extra or load_config()["founders"]):
        if names and f["name"] not in names:
            continue
        t0 = time.time()
        lm = LM(f["species"], gate).load()
        plain = read_persona(lm)                       # the species before anything is pushed
        if f.get("seed"):
            bias, rep = seed_founder(lm, orch, judge, f["seed"], emit=lambda t, n=f["name"]: print(f"[{n}] {t}", flush=True))
        else:
            bias, rep = Bias(lm.key, meta={"origin": None, "founder": True}), {"species": lm.key, "seed": None, "accepted": True}
        bias.meta["name"] = f["name"]
        path = os.path.join(DATA, f["name"])
        old = os.path.join(BENCH, f["name"] + ".json")
        if os.path.exists(old) and os.path.exists(path + ".json"):   # written targets are sampled: runs differ. Keep the best.
            with open(old, encoding="utf-8") as fh:
                was = json.load(fh)
            if was.get("seed") == f.get("seed") and was.get("species") == lm.key and                     (bool(was.get("accepted")), was.get("style") or 0.0) >= (bool(rep.get("accepted")), rep.get("style") or 0.0):
                print(f"{f['name']} ({lm.key}): this attempt reached style {rep.get('style')}; the saved founder (style {was.get('style')}, "
                      f"{'accepted' if was.get('accepted') else 'not accepted'}) is kept", flush=True)
                history(f"founder {f['name']} (attempt, not kept)", f"style {rep.get('style')} against the saved {was.get('style')}")
                lm.unload()
                del lm
                continue
        bias.apply(lm)
        probes = read_persona(lm)
        bias.save(path)
        with open(path + ".probes.json", "w", encoding="utf-8") as fh:
            json.dump({"name": f["name"], "species": lm.key, "replies": probes, "plain": plain}, fh, indent=1, ensure_ascii=False)
        rep.update(name=f["name"], seconds=round(time.time() - t0, 1))
        with open(os.path.join(BENCH, f["name"] + ".json"), "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, ensure_ascii=False)
        acts, free = rep.get("acts") or {}, rep.get("acting") or {}
        summary = (f"{f['name']} ({lm.key}): {'accepted' if rep.get('accepted') else 'NOT accepted'}{' (clear)' if rep.get('clear') else ''}, "
                   f"style of its lines {rep.get('style')} (untouched {rep.get('untouched_style')}), acting {acts.get('valid_rate')} valid / "
                   f"{acts.get('fitting_rate')} fitting (plain {acts.get('plain_fitting_rate')}), {rep.get('neurons')} neurons in the "
                   f"{rep.get('band')} band at x{rep.get('scale')} ({rep.get('share')} of the strongest coherent level), from scratch: "
                   f"{free.get('lines_said')} lines at style {free.get('style_of_lines')}, fallback {rep.get('fallback')}, {rep['seconds']} s")
        history(f"founder {f['name']}", summary)
        print(summary, flush=True)
        lm.unload()
        del lm
    orch.stop()


def apart():
    founders = [f for f in load_config()["founders"] if f.get("seed") and os.path.exists(os.path.join(DATA, f["name"] + ".probes.json"))]
    sets = []
    for f in founders:
        with open(os.path.join(DATA, f["name"] + ".probes.json"), encoding="utf-8") as fh:
            sets.append((f["seed"], [tuple(x) for x in json.load(fh)["replies"]]))
    orch = Orchestrator(slots=4, ctx_per_slot=4096).start()
    res = tell_apart(orch, sets)
    res["by_voice"] = tell_apart_by_voice(orch, sets)   # without the seeds: do the six differ from one another?
    orch.stop()
    res["founders"] = [f["name"] for f in founders]
    res["chance"] = round(1 / len(founders), 3)
    with open(os.path.join(BENCH, "tell_apart.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    history("founders told apart", res)
    for label, r in (("matched to its seed", res), ("told apart by voice", res["by_voice"])):
        print(f"{label}: {r['accuracy']:.0%} (chance {res['chance']:.0%})")
        for name, row in zip(res["founders"], r["confusion"]):
            print(f"  {name:6s} {row}")


if __name__ == "__main__":
    if sys.argv[1] == "seed":
        seed(sys.argv[2:])
    elif sys.argv[1] == "one":   # one more founder that is not in the config: one <name> <species> "<seed>"
        seed([], extra=[{"name": sys.argv[2], "species": sys.argv[3], "seed": sys.argv[4]}])
    else:
        apart()
