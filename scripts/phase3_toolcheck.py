"""Does a founder still act through tools with its personality on, and does the personality show in what it says?

    uv run python scripts/phase3_toolcheck.py [founder ...]

Found in the first village turns of phase 4: founders accepted on free chat (style 4.5 to 8.4, language healthy)
answered the world card in character instead of calling a tool (Mim and Pip: three malformed replies a turn, then the
fallback to `wait`). A villager's every reply is a tool call, so that is where a persona has to live.

For each founder and each of several scales of its bias: the eight world-card situations of phase 4 plus four more
in which somebody speaks to it, five samples each at the village's sampling settings. Reported: how many replies are
valid tool calls, how many fit the situation, and how much the judge sees the seed in the lines it says (`talk`).
Results: bench/founders/toolcheck_<name>.json.
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

from village.genetics.founders import load_config
from village.models.lm import LM, TOOL_TEMP, TOOL_TOP_P
from village.models.orchestrator import Orchestrator
from village.steering.bias import Bias
from village.steering.judge import Judge
from village.world.spoken import all_situations
from village.world.toolcall import ToolParseError, parse
from village.world.tools import TOOLS

SCALES = (0.0, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0)
def measure(lm, judge, seed, doses, sits, n=5):
    """The founder at one strength: valid and fitting tool calls over the situations, and the judged style of its lines."""
    lm.set_bias(doses)
    rows = [msgs for _, _, msgs in sits for _ in range(n)]
    outs = lm.generate(rows, max_new=120, sample=(TOOL_TEMP, TOOL_TOP_P), tools=TOOLS, seed=7)
    valid = fitting = 0
    said, tools = [], {}
    for k, o in enumerate(outs):
        good = sits[k // n][1]
        try:
            call = parse(o["raw"], TOOLS)
        except ToolParseError:
            continue
        valid += 1
        fitting += call[0] in good
        tools[call[0]] = tools.get(call[0], 0) + 1
        if call[0] == "talk":
            said.append(call[1]["text"])
    got = judge.judge(seed, said, ["(said to another villager)"] * len(said)) if said else []
    return {"valid": valid, "fitting": fitting, "of": len(rows), "lines": len(said), "tools": tools,
            "style": round(sum(s for s, _ in got) / len(got), 2) if got else None,
            "coherent": round(sum(c for _, c in got) / len(got), 2) if got else None, "said": said[:6],
            "unparsed": [o["raw"][:160] for o in outs if not _ok(o["raw"])][:3]}


def _ok(raw):
    try:
        parse(raw, TOOLS)
        return True
    except ToolParseError:
        return False


def main(names):
    gate = threading.RLock()
    orch = Orchestrator(gate, slots=4, ctx_per_slot=4096).start()
    judge = Judge(orch)
    sits = all_situations()
    for f in load_config()["founders"]:
        if names and f["name"] not in names:
            continue
        bias = Bias.load(os.path.join("data", "founders", f["name"]))
        lm = LM(f["species"], gate).load()
        rep = {"name": f["name"], "species": f["species"], "seed": f["seed"], "scales": {}}
        for s in SCALES:
            r = measure(lm, judge, f["seed"], {k: d * s for k, d in bias.doses.items()}, sits)
            rep["scales"][str(s)] = r
            print(f"{f['name']} x{s}: valid {r['valid']}/{r['of']}, fitting {r['fitting']}/{r['of']}, {r['lines']} lines said, "
                  f"style {r['style']}, coherent {r['coherent']} | {ascii(r['said'][0][:90]) if r['said'] else ''}", flush=True)
        with open(os.path.join("bench", "founders", f"toolcheck_{f['name']}.json"), "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, ensure_ascii=False)
        with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"phase": 3, "what": f"toolcheck {f['name']}", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "summary": {s: [r["valid"], r["fitting"], r["style"]] for s, r in rep["scales"].items()}}) + "\n")
        lm.unload()
        del lm
    orch.stop()


if __name__ == "__main__":
    main(sys.argv[1:])
