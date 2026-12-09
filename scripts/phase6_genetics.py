"""Phases 5 and 6 in one running village: the starting six live with experience and genetics switched on.

    uv run python scripts/phase6_genetics.py day [hours] [name]      a fresh village for that many game hours (default 24)
    uv run python scripts/phase6_genetics.py family [name] [species] continue it until one pregnancy has ended
    uv run python scripts/phase6_genetics.py more [hours] [name]     continue it for more game hours

`day` reports what experience did in a village day (bench/experience/<name>_day.json): interactions and verdicts,
neuron steps, language checks and rollbacks, how far each bias moved, seconds added per interaction, readouts.

`family` reports one pregnancy from pairing to birth (bench/genetics/<name>_family<n>.json). Small models rarely both
choose propose_family on the same day; if no pair has formed by itself after six more game hours, the script
arranges one (the two fittest villagers with the highest mutual affinity) and says so in the report: everything after
the pairing is the village's own mechanism. A species given on the command line fixes the child's species (to
exercise the swap to a species that is not loaded).
"""
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, ".")

from village.runtime import Runtime
from village.world import rules
from village.world.tools import TOOLS


def history(phase, what, summary):
    with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"phase": phase, "what": what, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary}, ensure_ascii=False) + "\n")
    print(summary, flush=True)


class Watch:
    """Counts what happens in the village while it runs, and prints it."""

    def __init__(self, rt):
        self.rt, self.v = rt, rt.village
        self.turns, self.first, self.fallback, self.refused = Counter(), Counter(), Counter(), Counter()
        self.tools, self.secs, self.talk = {}, [], Counter()
        self.experience, self.nights, self.rollbacks, self.genetics = [], [], [], []
        self.prompts, self.rule1 = 0, set()
        self.v.listeners.append(self.on_event)

    def on_event(self, e):
        v, k = self.v, e["kind"]
        if k == "turn":
            n = e["name"]
            self.turns[n] += 1
            self.first[n] += "error" not in e["tries"][0]
            self.fallback[n] += bool(e["fallback"])
            self.refused[n] += not e["ok"]
            self.tools.setdefault(n, Counter())[e["tool"]] += 1
            self.secs.append(e["seconds"])
            mind = v.minds.get(n)
            if mind is not None:
                for t in e["tries"]:   # rule 1 on every prompt as the model received it
                    self.prompts += 1
                    for bad in rules.violations(mind.lm.render(t["messages"], TOOLS), t["messages"]):
                        self.rule1.add(f"{mind.lm.key}: {bad}")
            say = f' "{e["args"]["text"][:100]}"' if e["tool"] == "talk" else ""
            print(f"  {v.world.time_text()[:13]} {n:6s} {e['tool']:14s} {'' if e['ok'] else 'x '}{say or e['result'][:80]}".encode("ascii", "replace").decode(), flush=True)
        elif k == "interaction":
            self.talk[e["type"]] += 1
        elif k == "experience":
            self.experience.append({x: e[x] for x in ("type", "participants", "verdicts", "changes", "seconds", "minute")})
            print("    experience: " + "; ".join(f"{n} {x['valence']:+.1f}x{x['intensity']:.1f} -> {e['changes'][n].get('neurons', 0)} neurons"
                                                 for n, x in e["verdicts"].items()) + f" ({e['seconds']['all']} s)", flush=True)
        elif k in ("night", "rollback"):
            (self.nights if k == "night" else self.rollbacks).append({x: y for x, y in e.items() if not x.startswith("_")})
            print(f"    {k}: {json.dumps({x: e.get(x) for x in ('name', 'summary', 'language_ok', 'push_total', 'why')}, ensure_ascii=False)[:260]}".encode("ascii", "replace").decode(), flush=True)
        elif k in ("fitness", "genetics", "pregnancy", "pregnancy_failed", "birth", "proposal"):
            self.genetics.append({x: y for x, y in e.items() if x not in ("rounds", "child_replies")})
            text = e.get("text") or json.dumps({x: y for x, y in e.items() if x in ("fitness", "eligible", "a", "b", "retiring", "child", "retired", "final", "from", "to", "mutual", "convergence")})
            print(f"    [{k}] {text[:300]}".encode("ascii", "replace").decode(), flush=True)


def pushes(rt):
    return {n: {"push": round(sum(m.lm.push_size(m.bias.doses)), 3), "neurons": len(m.bias)} for n, m in rt.village.minds.items()}


def day(hours=24.0, name="proof"):
    os.makedirs(os.path.join("bench", "experience"), exist_ok=True)
    rt = Runtime(name, fresh=True).start()
    w, ex = Watch(rt), rt.experience
    start, t0 = pushes(rt), time.time()
    rt.run(hours)
    took, v = time.time() - t0, rt.village
    turns = sum(w.turns.values())
    vals = [x["valence"] for e in w.experience for x in e["verdicts"].values()]
    secs = sorted(e["seconds"]["all"] for e in w.experience)
    tsec = sorted(w.secs)
    end = pushes(rt)
    rep = {"name": name, "game_hours": hours, "wall_minutes": round(took / 60, 1), "turns": turns,
           "valid_first_try": round(sum(w.first.values()) / max(1, turns), 3), "fell_back_to_wait": sum(w.fallback.values()),
           "calls_the_world_refused": round(sum(w.refused.values()) / max(1, turns), 3),
           "seconds_per_turn": {"median": tsec[len(tsec) // 2] if tsec else None, "p90": tsec[int(len(tsec) * 0.9)] if tsec else None},
           "interactions": dict(w.talk),
           "verdicts": {"n": len(vals), "mean_valence": round(sum(vals) / max(1, len(vals)), 2), "negative": sum(x < -0.25 for x in vals), "positive": sum(x > 0.25 for x in vals)},
           "experience": {k: x for k, x in ex.stats.items() if k != "seconds"},
           "seconds_added_per_interaction": {"median": secs[len(secs) // 2] if secs else None, "max": secs[-1] if secs else None},
           "bias": {n: {"start": start[n], "end": end.get(n)} for n in start},
           "relationships": {n: {o: round(r["affinity"], 2) for o, r in v.memory.relationships(n).items()} for n in v.minds},
           "readouts": ex.readouts, "nights": w.nights, "rollbacks": w.rollbacks,
           "per_villager": {n: {"turns": w.turns[n], "first_try": w.first[n], "tools": dict(w.tools.get(n, {})),
                                "needs_now": {k: round(x) for k, x in v.world.villagers[n].needs.items()}} for n in v.minds},
           "rule1": {"prompts_checked": w.prompts, "violations": sorted(w.rule1)},
           "fitness": rt.genetics.history[-1] if rt.genetics.history else None,
           "sample_memories": {n: [t for _, t in v.memory.recent(n, 6)] for n in v.minds},
           "sample_experience": w.experience[:6]}
    rep["summary"] = (f"{name}: {hours:g} game hours in {rep['wall_minutes']} min, {turns} turns (valid at first try {rep['valid_first_try']:.1%}), "
                      f"{dict(w.talk)}, {ex.stats['steps']} neuron steps, {ex.stats['checks']} language checks, {ex.stats['rollbacks']} rollbacks, "
                      f"median {rep['seconds_added_per_interaction']['median']} s added per interaction, mean valence {rep['verdicts']['mean_valence']:+.2f}, "
                      f"rule 1 {'clean' if not w.rule1 else 'VIOLATED'} on {w.prompts} prompts")
    with open(os.path.join("bench", "experience", f"{name}_day.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
    history(5, f"village day {name}", rep["summary"])
    rt.close()


def family(name="proof", species=None):
    os.makedirs(os.path.join("bench", "genetics"), exist_ok=True)
    rt = Runtime(name).start()
    w, g, v = Watch(rt), rt.genetics, rt.village
    g.cfg["birth_every_days"] = 0
    if species:
        g.pick_species = lambda retiring, other: (species, "chosen for this test")
    if not g.fitness:
        g.new_day()
    n_before, t0 = len(g.births) + len(g.failed), time.time()
    arranged, waited = False, 0
    while g.pregnancy is None and waited < 6:
        rt.run(1)
        waited += 1
    if g.pregnancy is None:      # no pair formed by itself: arrange one, and say so
        el = g.eligible() or g.living()
        pairs = [(min((v.memory.relationship(a, b) or {"affinity": 0})["affinity"], (v.memory.relationship(b, a) or {"affinity": 0})["affinity"]), a, b)
                 for i, a in enumerate(el) for b in el[i + 1:]]
        if not pairs:
            pairs = [(0.0, g.living()[0], g.living()[1])]
        _, a, b = max(pairs)
        arranged = True
        print(f"no pair formed by itself in {waited} game hours: arranging {a} and {b}", flush=True)
        g.start(a, b)
    pair = dict(g.pregnancy)
    turns_at_start = v.turns
    while g.pregnancy is not None:
        v.run(turns=6)
    rt.save()
    done = (g.births + g.failed)[n_before:] if len(g.births) + len(g.failed) > n_before else []
    born = [b for b in g.births if b.get("parents") == [pair["a"], pair["b"]]][-1:] if g.births else []
    rep = {"name": name, "pair": [pair["a"], pair["b"]], "retiring": pair["retiring"], "arranged_by_the_script": arranged,
           "hours_waited_for_a_natural_pair": waited, "fitness": g.fitness, "eligible": g.eligible(),
           "turns_taken_while_expecting": v.turns - turns_at_start, "wall_minutes": round((time.time() - t0) / 60, 1),
           "delivered": bool(born), "result": (born or done or [None])[-1], "living_after": g.living(),
           "species_loaded_after": sorted(rt.lms), "lineage": g.lineage,
           "archive": sorted(os.listdir(os.path.join(rt.folder, "archive"))) if os.path.isdir(os.path.join(rt.folder, "archive")) else [],
           "events": [e for e in w.genetics if e["kind"] != "fitness"][-40:]}
    if born:      # the child lives in the village: a few of its own turns
        child = born[0]["child"]
        before = w.turns[child]
        v.run(turns=4 * len(g.living()))
        rep["child"] = {"name": child, "turns": w.turns[child] - before, "valid_first_try": w.first[child], "tools": dict(w.tools.get(child, {})),
                        "card_knows_parents": "Your parents are" in json.dumps(v.memory.recent(child, 3)) or bool(v.world.villagers[child].parents),
                        "memories": [t for _, t in v.memory.recent(child, 6)]}
        rt.save()
    r = rep["result"] or {}
    fin = r.get("final") or {}
    rep["summary"] = (f"{name}: {pair['a']} x {pair['b']} ({'arranged' if arranged else 'paired by themselves'}) -> "
                      f"{r.get('child_species')} ({r.get('species_why')}): A {fin.get('a', 0):.0%}, B {fin.get('b', 0):.0%}, plain {fin.get('plain', 0):.0%}, "
                      f"{'BORN as ' + born[0]['child'] + ', ' + born[0]['retired'] + ' retired' if born else 'pregnancy failed'}; "
                      f"{rep['turns_taken_while_expecting']} villager turns were taken while expecting; gestation {r.get('gestation_gpu_seconds')} s of GPU; "
                      f"species loaded now: {', '.join(sorted(rt.lms))}")
    n = len([f for f in os.listdir(os.path.join("bench", "genetics")) if f.startswith(name + "_family")]) + 1
    with open(os.path.join("bench", "genetics", f"{name}_family{n}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
    history(6, f"village family {name} #{n}", rep["summary"])
    rt.close()


def more(hours=24.0, name="proof"):
    rt = Runtime(name).start()
    Watch(rt)
    rt.run(hours)
    g = rt.genetics
    history(6, f"village {name} continued", f"{name}: now {rt.village.world.time_text()}; living {g.living()}; fitness {g.fitness}; "
            f"{len(g.births)} born, {len(g.failed)} failed")
    rt.close()


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "day":
        day(float(a[0]) if a else 24.0, a[1] if len(a) > 1 else "proof")
    elif cmd == "family":
        family(a[0] if a else "proof", a[1] if len(a) > 1 else None)
    else:
        more(float(a[0]) if a else 24.0, a[1] if len(a) > 1 else "proof")
