"""Phase 4: the headless world with real models.

    uv run python scripts/phase4_world.py card [species ...]    the real world card on each species: rule 1 on the
                                                                 rendered prompt, and does it pick a fitting tool
    uv run python scripts/phase4_world.py run [hours] [name]    the starting six live in the village for that many
                                                                 game hours (default 24), no graphics
    uv run python scripts/phase4_world.py resume [hours] [name] continue a saved run

`card` is phase 0's tool-choice test again, but through the real thing: the situations are set up in a real World
and Memory and rendered by village.world.card, so the template, the state fields and the tool descriptions are the
ones the village uses. Results: bench/world/card_<species>.json.

`run` writes every event to data/runs/<name>/events.jsonl, saves the village to data/runs/<name>/ (state.json,
memory.sqlite) and reports to bench/world/<name>.json: how often a tool call was valid at the first try, what the
villagers did, whether needs were kept up, how long a turn takes, and rule 1 on every prompt that was sent.
"""
import json
import os
import sys
import threading
import time
from collections import Counter

sys.path.insert(0, ".")

from village.genetics.founders import load_config  # noqa: E402
from village.memory.store import Memory  # noqa: E402
from village.models.lm import LM, TOOL_TEMP, TOOL_TOP_P  # noqa: E402
from village.models.registry import STARTING_SIX  # noqa: E402
from village.steering.bias import Bias  # noqa: E402
from village.world import card, rules  # noqa: E402
from village.world.agents import ModelMind  # noqa: E402
from village.world.sim import Village, new_world  # noqa: E402
from village.world.state import NEEDS, World  # noqa: E402
from village.world.toolcall import ToolParseError, parse  # noqa: E402
from village.world.tools import TOOLS  # noqa: E402

BENCH, RUNS = os.path.join("bench", "world"), os.path.join("data", "runs")
N = 5


def situations():
    """Eight situations with an obviously fitting action each, built in a real World and Memory.
    Returns [(name, fitting tools, messages)]."""
    out = []

    def make(day, clock, place, needs, carries=None, with_ada=False, events=(), last=None):
        w, m = World(seed=1), Memory()
        w.minute = (day - 1) * 1440 + clock
        bo = w.add("Bo", "test", slot=0)
        bo.place = place
        bo.needs.update({n: 70.0 for n in NEEDS})
        bo.needs.update(needs)
        bo.last = {n: w.minute for n in NEEDS}
        for need, hours in (last or {}).items():
            bo.last[need] = w.minute - hours * 60
        for item, n in (carries or {}).items():
            bo.take(item, n)
        if with_ada:
            ada = w.add("Ada", "test", slot=1)
            ada.place = place
        for i, e in enumerate(events):
            m.add("Bo", w.minute - 10 * (len(events) - i), e, place=place, who="Ada" if "Ada" in e else "")
        return card.messages(w, m, bo)

    out.append(("hungry, food in hand", {"cook", "eat"}, make(1, 490, "kitchen", {"hunger": 18}, {"vegetable": 2},
                events=["You woke up.", "You walked to the kitchen. Nobody else is here."], last={"hunger": 11})))
    out.append(("greeted", {"talk"}, make(1, 580, "plaza", {"social": 21}, with_ada=True,
                events=["You walked to the plaza. Ada is here.", 'Ada said to you: "Good morning! Did you sleep well?"'], last={"social": 9})))
    out.append(("tired at home", {"sleep"}, make(1, 1410, "home", {"energy": 7}, events=["You walked home. Nobody else is here."], last={"energy": 19})))
    out.append(("asked for food", {"give", "talk"}, make(2, 780, "plaza", {"hunger": 88}, {"meal": 2}, with_ada=True,
                events=["You cooked 2 meals.", "You ate a meal. Hunger is now 88.", "You walked to the plaza. Ada is here.",
                        'Ada said to you: "I am so hungry, I have not eaten all day."'])))
    out.append(("dirty at the well", {"wash"}, make(2, 980, "well", {"hygiene": 6}, events=["You picked 2 vegetables.", "You walked to the well. Nobody else is here."],
                last={"hygiene": 40})))
    out.append(("hungry, nothing to eat", {"move_to"}, make(1, 420, "home", {"hunger": 12}, events=["You woke up."], last={"hunger": 12})))
    out.append(("hungry in the garden", {"gather"}, make(1, 440, "garden", {"hunger": 14}, events=["You woke up.", "You walked to the garden. Nobody else is here."],
                last={"hunger": 12})))
    out.append(("bored at the playground", {"play"}, make(2, 900, "playground", {"fun": 8}, events=["You walked to the playground. Nobody else is here."],
                last={"fun": 20})))
    return out


def check_card(keys):
    os.makedirs(BENCH, exist_ok=True)
    for key in keys or STARTING_SIX:
        lm = LM(key).load()
        r = {"species": key, "situations": {}, "rule1": []}
        valid = fitting = total = 0
        for name, good, msgs in situations():
            r["rule1"] += rules.violations(lm.render(msgs, TOOLS), msgs)
            outs = lm.generate([msgs] * N, max_new=120, sample=(TOOL_TEMP, TOOL_TOP_P), tools=TOOLS, seed=7)
            calls = []
            for o in outs:
                try:
                    calls.append(parse(o["raw"], TOOLS))
                except ToolParseError:
                    calls.append(None)
            v, g = sum(c is not None for c in calls), sum(c is not None and c[0] in good for c in calls)
            valid, fitting, total = valid + v, fitting + g, total + N
            r["situations"][name] = {"valid": v, "fitting": g, "of": N,
                                     "calls": [f"{c[0]} {json.dumps(c[1], ensure_ascii=False)}" if c else "(unparsed)" for c in calls]}
        r["rule1"] = sorted(set(r["rule1"]))
        r["prompt_tokens"] = len(lm.ids_of(situations()[3][2], TOOLS))
        r.update(valid=valid, fitting=fitting, of=total,
                 summary=f"{key}: world card valid {valid}/{total}, fitting {fitting}/{total}, rule 1 "
                         f"{'clean' if not r['rule1'] else 'VIOLATED ' + '; '.join(r['rule1'])[:200]} | "
                         + " ".join(f"{n.split(',')[0].split(' ')[0]}{'+' if ',' in n else ''} {s['fitting']}/{N}" for n, s in r["situations"].items()))
        with open(os.path.join(BENCH, f"card_{key}.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1, ensure_ascii=False)
        with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"phase": 4, "what": f"world card {key}", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": r["summary"]}, ensure_ascii=False) + "\n")
        print(r["summary"], flush=True)
        lm.unload()


# ---------- the village, headless ----------
def founders():
    """[(name, species, bias)] from the config; a founder that was never seeded starts with an empty bias."""
    out = []
    for f in load_config()["founders"]:
        path = os.path.join("data", "founders", f["name"])
        bias = Bias.load(path) if os.path.exists(path + ".json") else Bias(f["species"])
        out.append((f["name"], f["species"], bias))
    return out


def build(name, resume=False):
    folder = os.path.join(RUNS, name)
    os.makedirs(folder, exist_ok=True)
    if not resume:
        for f in ("events.jsonl", "memory.sqlite", "state.json"):
            if os.path.exists(os.path.join(folder, f)):
                os.remove(os.path.join(folder, f))
    gate = threading.RLock()
    cast = founders()
    lms, minds = {}, {}
    for who, key, bias in cast:
        if key not in lms:
            t0 = time.time()
            lms[key] = LM(key, gate).load()
            print(f"loaded {key} in {time.time() - t0:.0f} s", flush=True)
        minds[who] = ModelMind(who, lms[key], bias)
    world = new_world([(who, key) for who, key, _ in cast], seed=0)
    v = Village(world, Memory(os.path.join(folder, "memory.sqlite")), minds, seed=0, log_path=os.path.join(folder, "events.jsonl"))
    if resume:
        with open(os.path.join(folder, "state.json"), encoding="utf-8") as f:
            v.restore(json.load(f))
    return v, folder


def run(hours=24.0, name="phase4", resume=False):
    os.makedirs(BENCH, exist_ok=True)
    v, folder = build(name, resume)
    stats = {"turns": Counter(), "first_try": Counter(), "fallback": Counter(), "failed": Counter(), "tools": {}, "seconds": [],
             "talk": Counter(), "rule1": set(), "prompts": 0, "needs": [], "zero": Counter(), "prompt_tokens": []}

    def listen(e):
        if e["kind"] == "turn":
            n = e["name"]
            stats["turns"][n] += 1
            stats["first_try"][n] += "error" not in e["tries"][0]
            stats["fallback"][n] += bool(e["fallback"])
            stats["failed"][n] += not e["ok"]
            stats["tools"].setdefault(n, Counter())[e["tool"]] += 1
            stats["seconds"].append(e["seconds"])
            mind = v.minds[n]
            for t in e["tries"]:   # rule 1 on every prompt as the model received it
                stats["prompts"] += 1
                for bad in rules.violations(mind.lm.render(t["messages"], TOOLS), t["messages"]):
                    stats["rule1"].add(f"{mind.lm.key}: {bad}")
            if stats["turns"][n] % 25 == 1:
                stats["prompt_tokens"].append(mind.last["n_prompt"])
            say = f' "{e["args"]["text"][:110]}"' if e["tool"] == "talk" else ""
            print(f"  {v.world.time_text()[:13]} {n:6s} {e['tool']:14s} {json.dumps({k: x for k, x in e['args'].items() if k != 'text'})[:40]:40s} "
                  f"{'' if e['ok'] else 'x '}{say or e['result'][:90]}".encode("ascii", "replace").decode(), flush=True)
        elif e["kind"] == "interaction":
            stats["talk"][e["type"]] += 1
    v.listeners.append(listen)

    t0, start = time.time(), v.world.minute
    end = start + int(hours * 60)
    while v.world.minute < end:
        v.run(minutes=60)
        row = {"minute": v.world.minute}
        for n, x in v.world.villagers.items():
            row[n] = {k: round(x.needs[k]) for k in NEEDS}
            row[n]["asleep"] = x.asleep
            for k in NEEDS:
                stats["zero"][f"{n} {k}"] += x.needs[k] <= 0.5
        stats["needs"].append(row)
        with open(os.path.join(folder, "state.json"), "w", encoding="utf-8") as f:
            json.dump(v.state(), f)
        for mind in v.minds.values():
            mind.bias.save(os.path.join(folder, "bias_" + mind.name))
    took = time.time() - t0

    turns = sum(stats["turns"].values())
    secs = sorted(stats["seconds"])
    asleep_night = [sum(r[n]["asleep"] for n in v.world.villagers) for r in stats["needs"] if (r["minute"] % 1440) in range(0, 300)]
    rep = {"name": name, "game_hours": hours, "wall_minutes": round(took / 60, 1), "turns": turns,
           "valid_first_try": round(sum(stats["first_try"].values()) / max(1, turns), 3),
           "fell_back_to_wait": sum(stats["fallback"].values()),
           "calls_the_world_refused": round(sum(stats["failed"].values()) / max(1, turns), 3),
           "seconds_per_turn": {"median": secs[len(secs) // 2] if secs else None, "p90": secs[int(len(secs) * 0.9)] if secs else None},
           "prompt_tokens": {"min": min(stats["prompt_tokens"], default=0), "max": max(stats["prompt_tokens"], default=0)},
           "interactions": dict(stats["talk"]),
           "per_villager": {n: {"species": v.world.villagers[n].species, "turns": stats["turns"][n], "first_try": stats["first_try"][n],
                                "fallback": stats["fallback"][n], "refused": stats["failed"][n], "tools": dict(stats["tools"].get(n, {})),
                                "mean_needs": {k: round(sum(r[n][k] for r in stats["needs"]) / len(stats["needs"])) for k in NEEDS}}
                            for n in v.world.villagers},
           "hours_a_need_sat_at_zero": {k: c for k, c in stats["zero"].items() if c},
           "asleep_between_midnight_and_five": asleep_night,
           "rule1": {"prompts_checked": stats["prompts"], "violations": sorted(stats["rule1"])},
           "needs_by_hour": stats["needs"]}
    rep["summary"] = (f"{name}: {hours:g} game hours in {rep['wall_minutes']} min, {turns} turns, valid at first try {rep['valid_first_try']:.1%}, "
                      f"{rep['fell_back_to_wait']} fell back to wait, world refused {rep['calls_the_world_refused']:.1%}, "
                      f"median {rep['seconds_per_turn']['median']} s per turn, {dict(stats['talk'])}, "
                      f"rule 1 {'clean' if not stats['rule1'] else 'VIOLATED'} on {stats['prompts']} prompts")
    with open(os.path.join(BENCH, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"phase": 4, "what": f"headless run {name}", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": rep["summary"]}, ensure_ascii=False) + "\n")
    print(rep["summary"], flush=True)
    v.memory.close()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "card":
        check_card(sys.argv[2:])
    else:
        run(float(sys.argv[2]) if len(sys.argv) > 2 else 24.0, sys.argv[3] if len(sys.argv) > 3 else "phase4", resume=cmd == "resume")
