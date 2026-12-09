"""Phase 5: experience changes neurons.

    uv run python scripts/phase5_experience.py drift [learner species] [partner founder] [conversations]
    uv run python scripts/phase5_experience.py rollback [species]
    uv run python scripts/phase5_experience.py run [hours] [name]

drift     the mechanism in isolation. A plain villager (no bias) talks with a founder again and again, in a real
          two-villager village, with the verdict fixed by hand: every conversation "went well" in one arm, "went
          badly" in the other, and a third arm changes no neurons. Before and after, the judge scores how much the
          learner's free-running replies sound like the founder's. If experience works as section 6 says, the good arm
          moves toward the founder's manner and the bad arm does not. Also measured: seconds added per interaction.
rollback  rule 4: a villager is given a change that breaks its language; the language check must fail and the bias
          must return to exactly what it was.
run       the starting six live in the village with the orchestrator's real verdicts for that many game hours.

Results: bench/experience/*.json and one line each in bench/history.jsonl.
"""
import json
import os
import random
import sys
import threading
import time
from collections import Counter

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import torch  # noqa: E402

from village.genetics.probes import read_persona  # noqa: E402
from village.memory.store import Memory  # noqa: E402
from village.models.lm import LM  # noqa: E402
from village.models.orchestrator import Orchestrator  # noqa: E402
from village.steering.bias import Bias  # noqa: E402
from village.steering.imitate import HOLDOUT, TRAIN  # noqa: E402
from village.steering.judge import Judge  # noqa: E402
from village.world import rules  # noqa: E402
from village.world.agents import ModelMind  # noqa: E402
from village.world.experience import Experience  # noqa: E402
from village.world.sim import COOLDOWN, Village, new_world  # noqa: E402
from village.world.state import NEEDS  # noqa: E402
from village.world.tools import TOOLS  # noqa: E402

BENCH = os.path.join("bench", "experience")
PROMPTS = TRAIN + HOLDOUT


def history(what, summary):
    with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"phase": 5, "what": what, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary}, ensure_ascii=False) + "\n")
    print(summary, flush=True)


class Fixed:
    """The orchestrator with the verdict fixed by hand (everything else is passed through to the real one)."""

    def __init__(self, orch, valence):
        self.orch, self.valence = orch, valence

    def chat(self, prompt, schema=None, **kw):
        if schema is not None and "first" in schema.get("properties", {}):
            one = {"valence": self.valence, "intensity": 0.8, "affinity_change": 0.1 if self.valence > 0 else -0.1, "memory": ""}
            return {"json": {"first": dict(one), "second": dict(one)}}
        return self.orch.chat(prompt, schema=schema, **kw)

    def __getattr__(self, k):
        return getattr(self.orch, k)


def free_replies(lm, bias):
    bias.apply(lm)
    return [g["text"] for g in lm.generate([[{"role": "user", "content": p}] for p in PROMPTS], max_new=64)]


def drift(learner="ministral", partner="Lull", n=24):
    os.makedirs(BENCH, exist_ok=True)
    gate = threading.RLock()
    orch = Orchestrator(gate, slots=4, ctx_per_slot=4096).start()
    judge = Judge(orch)
    pb = Bias.load(os.path.join("data", "founders", partner))
    lms = {learner: LM(learner, gate).load()}
    if pb.species not in lms:
        lms[pb.species] = LM(pb.species, gate).load()
    with open(os.path.join("data", "founders", partner + ".probes.json"), encoding="utf-8") as f:
        manner = [r for _, r in json.load(f)["replies"][:5]]       # the founder's manner, as it really talks
    rep = {"learner": learner, "partner": partner, "partner_species": pb.species, "conversations": n, "arms": {}}

    def score(bias):
        texts = free_replies(lms[learner], bias)
        got = judge.judge(manner, texts, PROMPTS)
        return round(sum(s for s, _ in got) / len(got), 2), round(sum(c for _, c in got) / len(got), 2), texts

    for arm, valence in (("good", 0.8), ("bad", -0.8), ("none", 0.8)):
        bias = Bias(learner)
        before, coh0, _ = score(bias)
        world = new_world([("Ada", learner), (partner, pb.species)], seed=1)
        minds = {"Ada": ModelMind("Ada", lms[learner], bias), partner: ModelMind(partner, lms[pb.species], pb.copy())}
        v = Village(world, Memory(), minds, seed=1)
        ex = Experience(v, Fixed(orch, valence), judge, neurons=arm != "none")
        steps, talks = [], Counter()

        def listen(e):
            if e["kind"] == "experience":
                steps.append(e["changes"]["Ada"])
                talks[e["type"]] += 1
        v.listeners.append(listen)
        t0, guard = time.time(), 0
        while talks["conversation"] < n and guard < 6 * n:
            guard += 1
            for x in world.villagers.values():       # keep the two together, fed and awake: this is a test bench
                x.place, x.asleep = "plaza", False
                x.needs.update({k: 80.0 for k in NEEDS})
                x.needs["social"] = 15.0
                x.recent_calls = []
            world.minute += COOLDOWN + 5
            v.turn("Ada" if guard % 2 else partner)
        took = time.time() - t0
        after, coh1, texts = score(bias)
        lang = ex.check("Ada", why="end of the arm") if arm != "none" and len(bias) else True
        rep["arms"][arm] = {
            "valence": valence if arm != "none" else None, "like_partner_before": before, "like_partner_after": after,
            "coherence_before": coh0, "coherence_after": coh1, "neurons": len(bias), "push_total": round(sum(lms[learner].push_size(bias.doses)), 3),
            "interactions": dict(talks), "steps": ex.stats["steps"], "no_candidates": ex.stats["no_candidates"],
            "language_checks": ex.stats["checks"], "rollbacks": ex.stats["rollbacks"], "language_ok_at_end": lang,
            "seconds_per_interaction": round(sum(ex.stats["seconds"]) / max(1, len(ex.stats["seconds"])), 2),
            "wall_seconds": round(took), "sample_after": texts[:3], "last_steps": steps[-3:]}
        a = rep["arms"][arm]
        print(f"[{arm}] like {partner}: {before} -> {after}; coherence {coh0} -> {coh1}; {a['neurons']} neurons, push {a['push_total']}, "
              f"{a['steps']} steps, {a['rollbacks']} rollbacks, {a['seconds_per_interaction']} s per interaction", flush=True)
    g, b, z = (rep["arms"][k] for k in ("good", "bad", "none"))
    rep["moved"] = {k: round(x["like_partner_after"] - x["like_partner_before"], 2) for k, x in rep["arms"].items()}
    rep["summary"] = (f"drift {learner} with {partner}, {n} conversations: likeness to the partner moved {rep['moved']['good']:+.2f} when they went well, "
                      f"{rep['moved']['bad']:+.2f} when they went badly, {rep['moved']['none']:+.2f} with no neuron change; "
                      f"{g['seconds_per_interaction']} s added per interaction; rollbacks {g['rollbacks']}/{b['rollbacks']}")
    with open(os.path.join(BENCH, f"drift_{learner}_{partner}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    history(f"experience drift {learner}/{partner}", rep["summary"])
    orch.stop()


def rollback(key="ministral"):
    os.makedirs(BENCH, exist_ok=True)
    gate = threading.RLock()
    orch = Orchestrator(gate).start()
    judge = Judge(orch)
    lm = LM(key, gate).load()
    bias = Bias(key)
    world = new_world([("Ada", key)], seed=2)
    v = Village(world, Memory(), {"Ada": ModelMind("Ada", lm, bias)}, seed=2)
    ex = Experience(v, orch, judge)
    events = []
    v.listeners.append(events.append)
    rng = random.Random(0)
    small = {(s, rng.randrange(lm.inter)): 0.01 for s in range(4, lm.S - 6)}
    bias.add(small, {"kind": "test", "why": "a harmless change"})
    ok_small = ex.check("Ada", why="test: harmless change")
    kept = dict(bias.doses)
    broken = {(s, rng.randrange(lm.inter)): rng.choice((-1, 1)) * 0.6 for s in range(2, lm.S - 4) for _ in range(12)}
    bias.add(broken, {"kind": "test", "why": "a change large enough to break language"})
    lm.set_bias(bias.doses)
    texts = [g["text"] for g in lm.generate([[{"role": "user", "content": "Tell me about your day."}]], max_new=48)]
    ok_broken = ex.check("Ada", why="test: breaking change")
    restored = bias.doses == kept
    after = [g["text"] for g in lm.generate([[{"role": "user", "content": "Tell me about your day."}]], max_new=48)]
    rep = {"species": key, "harmless_change_passed": ok_small, "breaking_change_passed": ok_broken, "restored_exactly": restored,
           "rollback_events": len([e for e in events if e["kind"] == "rollback"]), "broken_reply": texts[0], "reply_after_rollback": after[0],
           "stats": {k: x for k, x in ex.stats.items() if k != "seconds"}}
    rep["summary"] = (f"rollback {key}: harmless change {'kept' if ok_small else 'ROLLED BACK'}, breaking change "
                      f"{'ROLLED BACK' if not ok_broken else 'kept (!)'}, bias restored exactly: {restored}")
    with open(os.path.join(BENCH, f"rollback_{key}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    history(f"experience rollback {key}", rep["summary"])
    orch.stop()


def run(hours=24.0, name="phase5"):
    import phase4_world as p4
    os.makedirs(BENCH, exist_ok=True)
    v, folder = p4.build(name)
    gate = next(iter(v.minds.values())).lm.gate
    orch = Orchestrator(gate).start()
    judge = Judge(orch)
    ex = Experience(v, orch, judge, folder=folder)
    start = {n: round(sum(m.lm.push_size(m.bias.doses)), 3) for n, m in v.minds.items()}
    seen = {"experience": [], "night": [], "rollback": [], "turns": 0, "first": 0, "talk": Counter(), "prompts": 0, "rule1": set(), "secs": []}

    def listen(e):
        if e["kind"] == "turn":
            seen["turns"] += 1
            seen["first"] += "error" not in e["tries"][0]
            seen["secs"].append(e["seconds"])
            mind = v.minds[e["name"]]
            for t in e["tries"]:
                seen["prompts"] += 1
                for bad in rules.violations(mind.lm.render(t["messages"], TOOLS), t["messages"]):
                    seen["rule1"].add(f"{mind.lm.key}: {bad}")
            say = f' "{e["args"]["text"][:110]}"' if e["tool"] == "talk" else ""
            print(f"  {v.world.time_text()[:13]} {e['name']:6s} {e['tool']:14s} {'' if e['ok'] else 'x '}{say or e['result'][:90]}".encode("ascii", "replace").decode(), flush=True)
        elif e["kind"] == "interaction":
            seen["talk"][e["type"]] += 1
        elif e["kind"] in ("experience", "night", "rollback"):
            seen[e["kind"]].append({k: x for k, x in e.items() if not k.startswith("_")})
            if e["kind"] == "experience":
                print("    experience: " + "; ".join(f"{n} valence {x['valence']:+.1f} x{x['intensity']:.1f} -> {e['changes'][n].get('neurons', 0)} neurons"
                                                     for n, x in e["verdicts"].items()) + f" ({e['seconds']['all']} s)", flush=True)
            else:
                print(f"    {e['kind']}: {json.dumps({k: x for k, x in e.items() if k in ('name', 'summary', 'language_ok', 'push_total', 'why', 'readout')}, ensure_ascii=False)[:300]}"
                      .encode("ascii", "replace").decode(), flush=True)
    v.listeners.append(listen)
    t0, end = time.time(), v.world.minute + int(hours * 60)
    while v.world.minute < end:
        v.run(minutes=60)
        with open(os.path.join(folder, "state.json"), "w", encoding="utf-8") as f:
            json.dump(v.state(), f)
        ex.save()
    took = time.time() - t0
    vals = [x["valence"] for e in seen["experience"] for x in e["verdicts"].values()]
    secs = sorted(e["seconds"]["all"] for e in seen["experience"])
    rep = {"name": name, "game_hours": hours, "wall_minutes": round(took / 60, 1), "turns": seen["turns"],
           "valid_first_try": round(seen["first"] / max(1, seen["turns"]), 3), "interactions": dict(seen["talk"]),
           "verdicts": {"n": len(vals), "mean_valence": round(sum(vals) / max(1, len(vals)), 2), "negative": sum(x < -0.25 for x in vals),
                        "positive": sum(x > 0.25 for x in vals)},
           "experience": {k: x for k, x in ex.stats.items() if k != "seconds"},
           "seconds_per_interaction": {"median": secs[len(secs) // 2] if secs else None, "max": secs[-1] if secs else None},
           "push_total": {n: {"start": start[n], "end": round(sum(m.lm.push_size(m.bias.doses)), 3), "neurons": len(m.bias)} for n, m in v.minds.items()},
           "relationships": {n: {o: round(r["affinity"], 2) for o, r in v.memory.relationships(n).items()} for n in v.minds},
           "readouts": ex.readouts, "nights": seen["night"], "rollbacks": seen["rollback"],
           "rule1": {"prompts_checked": seen["prompts"], "violations": sorted(seen["rule1"])},
           "sample_memories": {n: [t for _, t in v.memory.recent(n, 6)] for n in v.minds},
           "sample_experience": seen["experience"][:5]}
    rep["summary"] = (f"{name}: {hours:g} game hours in {rep['wall_minutes']} min, {seen['turns']} turns, {dict(seen['talk'])}, "
                      f"{ex.stats['steps']} neuron steps, {ex.stats['checks']} language checks, {ex.stats['rollbacks']} rollbacks, "
                      f"median {rep['seconds_per_interaction']['median']} s added per interaction, mean valence {rep['verdicts']['mean_valence']:+.2f}, "
                      f"rule 1 {'clean' if not seen['rule1'] else 'VIOLATED'} on {seen['prompts']} prompts")
    with open(os.path.join(BENCH, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    history(f"experience run {name}", rep["summary"])
    v.memory.close()
    orch.stop()


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "drift":
        drift(*(args[:2]), **({"n": int(args[2])} if len(args) > 2 else {}))
    elif cmd == "rollback":
        rollback(*args[:1])
    else:
        run(float(args[0]) if args else 24.0, args[1] if len(args) > 1 else "phase5")
