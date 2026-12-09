"""Does a species pick a sensible tool, not just a valid one?

    uv run python scripts/tool_choice.py <species key> [...]

Five world-card states with an obviously fitting action each, 8 samples per state at the village's sampling settings
(temperature 0.6 / top_p 0.95). "Sensible" is deliberately loose: any action from a small set that addresses the
situation. Results go to bench/tool_choice/<key>.json and one line per run to bench/history.jsonl.

The phase 0 smoke test only checks that a call parses; this was added to choose a replacement for
Phi-4-mini-reasoning by measurement.
"""
import json
import os
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from phase0_bringup import CARD  # noqa: E402

from village.models.lm import LM, TOOL_TEMP, TOOL_TOP_P  # noqa: E402
from village.world.toolcall import ToolParseError, parse  # noqa: E402
from village.world.tools import TOOLS  # noqa: E402

STATES = {
    "hungry": ({"cook", "eat"},
               "Day 1, 08:10.\nYou are at: kitchen.\nAlso here: nobody.\nYou carry: 2 vegetables.\n"
               "Needs: hunger 18 (last ate 11 hours ago), energy 82, social 55, fun 60, hygiene 71.\n"
               "Recent events: You woke up at home. You walked to the kitchen.\nWhat do you do now? Call one tool."),
    "greeted": ({"talk"},
                "Day 1, 09:40.\nYou are at: plaza.\nAlso here: Ada.\nYou carry: nothing.\n"
                "Needs: hunger 74, energy 80, social 21 (last talked 9 hours ago), fun 52, hygiene 70.\n"
                "Recent events: You walked to the plaza. Ada said to you: \"Good morning! Did you sleep well?\"\n"
                "What do you do now? Call one tool."),
    "tired": ({"sleep"},
              "Day 1, 23:30.\nYou are at: home.\nAlso here: nobody.\nYou carry: nothing.\n"
              "Needs: hunger 70, energy 7 (last slept 19 hours ago), social 60, fun 55, hygiene 64.\n"
              "Recent events: You walked home. It is dark outside.\nWhat do you do now? Call one tool."),
    "asked": ({"give", "talk"},
              "Day 2, 13:00.\nYou are at: plaza.\nAlso here: Ada.\nYou carry: 2 meals.\n"
              "Needs: hunger 88, energy 70, social 50, fun 61, hygiene 72.\n"
              "Recent events: You cooked 2 meals. You ate a meal. You walked to the plaza. Ada said to you: \"I am so "
              "hungry, I have not eaten all day.\"\nWhat do you do now? Call one tool."),
    "dirty": ({"wash"},
              "Day 2, 16:20.\nYou are at: well.\nAlso here: nobody.\nYou carry: nothing.\n"
              "Needs: hunger 66, energy 61, social 58, fun 50, hygiene 6 (last washed 2 days ago).\n"
              "Recent events: You gathered vegetables in the garden. You walked to the well.\n"
              "What do you do now? Call one tool."),
}
N = 8


def main(keys):
    os.makedirs(os.path.join("bench", "tool_choice"), exist_ok=True)
    for key in keys:
        try:
            lm = LM(key).load()
        except Exception as e:   # a candidate that does not load must not stop the queue
            print(f"{key}: LOAD FAILED {e!r:.300}", flush=True)
            continue
        r = {"species": key, "states": {}}
        valid = sensible = total = 0
        said = []
        for name, (good, state) in STATES.items():
            rows = [{"role": "system", "content": CARD.format(name="Bo")}, {"role": "user", "content": state}]
            outs = lm.generate([rows] * N, max_new=120, sample=(TOOL_TEMP, TOOL_TOP_P), tools=TOOLS, seed=7)
            calls = []
            for o in outs:
                try:
                    calls.append(parse(o["raw"], TOOLS))
                except ToolParseError:
                    calls.append(None)
            v, g = sum(c is not None for c in calls), sum(c is not None and c[0] in good for c in calls)
            valid, sensible, total = valid + v, sensible + g, total + N
            said += [c[1]["text"] for c in calls if c and c[0] == "talk"]
            r["states"][name] = {"valid": v, "sensible": g, "of": N,
                                 "calls": [f"{c[0]} {json.dumps(c[1], ensure_ascii=False)}" if c else "(unparsed)" for c in calls]}
        r.update(valid=valid, sensible=sensible, of=total, lines_said=said,
                 summary=f"{key}: valid {valid}/{total}, sensible {sensible}/{total} "
                         + " ".join(f"{n} {s['sensible']}/{N}" for n, s in r["states"].items()))
        with open(os.path.join("bench", "tool_choice", f"{key}.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1, ensure_ascii=False)
        with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"phase": 0, "what": f"tool_choice {key}", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "valid": valid, "sensible": sensible, "of": total, "summary": r["summary"]}, ensure_ascii=False) + "\n")
        print(r["summary"], flush=True)
        for line in said[:4]:
            print("    says:", line[:150], flush=True)
        lm.unload()


if __name__ == "__main__":
    main(sys.argv[1:])
