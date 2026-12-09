"""Phase 0 bring-up: what every species must show before anything is built on it.

    uv run python scripts/phase0_bringup.py species <key>         one species, in its own process (clean VRAM numbers)
    uv run python scripts/phase0_bringup.py orch                  the orchestrator alone
    uv run python scripts/phase0_bringup.py village <six keys>    six villagers + orchestrator loaded together

Per species: it loads in 4-bit from the text-only class; every MLP site's activations can be read; a push on the
input of the down projection equals the same push written as a vector on its output (the bias path the village
uses); a dose moves the residual by the fraction it claims; the chat template renders the tool schemas; and tool
calls parse at temperature 0.6 / top_p 0.95. Results go to bench/bringup/<key>.json and one line per run is appended
to bench/history.jsonl.
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, ".")
import torch  # noqa: E402

from village.models.lm import LM, TOOL_TEMP, TOOL_TOP_P  # noqa: E402
from village.models.registry import species as species_of  # noqa: E402
from village.world.toolcall import ToolParseError, parse  # noqa: E402
from village.world.tools import TOOLS  # noqa: E402

OUT = os.path.join("bench", "bringup")

# a draft of the neutral world card (the real template arrives with the world in phase 4)
CARD = ("This is a village simulation. You are {name}, one of the villagers.\n"
        "Places: home, kitchen, garden, well, plaza, playground, pond.\n"
        "Needs run from 0 (empty) to 100 (full) and fall over time: hunger, energy, social, fun, hygiene.\n"
        "Raw food is gathered in the garden or at the pond and can be cooked in the kitchen. Sleep happens at home.\n"
        "Each turn you act by calling exactly one tool.")
STATES = {
    "hungry": ("Day 1, 08:10.\nYou are at: kitchen.\nAlso here: nobody.\nYou carry: 2 vegetables.\n"
               "Needs: hunger 18 (last ate 11 hours ago), energy 82, social 55, fun 60, hygiene 71.\n"
               "Recent events: You woke up at home. You walked to the kitchen.\n"
               "What do you do now? Call one tool."),
    "greeted": ("Day 1, 09:40.\nYou are at: plaza.\nAlso here: Ada.\nYou carry: nothing.\n"
                "Needs: hunger 74, energy 80, social 21 (last talked 9 hours ago), fun 52, hygiene 70.\n"
                "Recent events: You walked to the plaza. Ada said to you: \"Good morning! Did you sleep well?\"\n"
                "What do you do now? Call one tool."),
}
N_SAMPLES = 8


def smi_used_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


def record(name, data):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    with open(os.path.join("bench", "history.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"phase": 0, "what": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                            **{k: v for k, v in data.items() if not isinstance(v, (list, dict)) or k == "summary"}},
                           ensure_ascii=False) + "\n")


def card_rows(lm, state, name="Bo"):
    """(messages, tools, whether the species' own chat template renders the tool schemas)."""
    rows = [{"role": "system", "content": CARD.format(name=name)}, {"role": "user", "content": STATES[state]}]
    return rows, TOOLS, lm.fam.tools != "block"


def species(key):
    r = {"species": key, "repo": species_of(key).repo}
    lm = LM(key).load()
    r.update(cls=type(lm.model).__name__, sites=lm.S, inter=lm.inter, hidden=lm.hidden, vram_gb=round(lm.vram_gb, 2),
             head_gb=round(lm.head_gb, 2),
             load_s=round(lm.load_s, 1), stop_tokens=[lm.tok.decode([i]) for i in sorted(lm.stop_ids)])
    chat = [{"role": "user", "content": "Hi! How is your morning going?"}]

    # 1. read: the mean activation of every neuron at every site over a reply
    own = lm.generate([chat], max_new=40)[0]
    cap = lm.forced([(chat, own["ids"])], capture=True)
    acts, resid = cap["acts"][0], cap["resid"][0]
    r["read"] = {"acts_shape": list(acts.shape), "finite": bool(torch.isfinite(acts).all()),
                 "share_nonzero": round(float((acts.abs() > 1e-4).float().mean()), 3), "reply": own["text"]}

    # 2. push: input side (the Explorer's hook) against output side (the village's bias path), three neurons at 0.5
    s = lm.S // 2
    ns = acts[s].abs().topk(3).indices.tolist()
    push = {(s, n): 0.5 for n in ns}
    base, a, b = lm.next_logits(chat), lm.next_logits(chat, inpush=push), lm.next_logits(chat, pushes=push)
    r["push"] = {"site": s, "neurons": ns, "effect_max_logit": round(float((a - base).abs().max()), 3),
                 "in_vs_out_max_logit": round(float((a - b).abs().max()), 4),
                 "in_vs_out_rel": round(float((a - b).norm() / (a - base).norm().clamp(min=1e-9)), 4)}

    # 3. dose: one neuron at dose d should move the block's residual by d x its median norm (all positions alike).
    # Reported as moved / d at a small and a large dose: 1.0 = the unit holds, falling with dose = the push saturates.
    doses = {}
    for site in (2, lm.S // 2, lm.S - 4):
        n = int(acts[site].abs().argmax())
        doses[site] = {}
        for d in (0.05, 0.5):
            moved = lm.forced([(chat, own["ids"])], capture=True, pushes=[{(site, n): d}], want_lp=False)["resid"][0]
            doses[site][d] = round(float((moved[site] - resid[site]).norm()) / lm.resid_p50[site] / d, 2)
    r["dose_moves_residual_by"] = doses

    # 4. the bias path: the same push as a stored personality bias
    lm.set_bias(push)
    c = lm.next_logits(chat)
    lm.set_bias({})
    r["push"]["bias_vs_row_push_max_logit"] = round(float((c - b).abs().max()), 4)
    r["push"]["restored_after_clear"] = bool((lm.next_logits(chat) - base).abs().max() < 1e-3)

    # 5. template: how the card and the tools are rendered
    rows, tools, native = card_rows(lm, "hungry")
    text = lm.render(rows, tools)
    r["native_tools"], r["prompt_tokens"], r["rendered_prompt"] = native, len(lm.ids_of(rows, tools)), text
    r["default_system_text"] = lm.render([{"role": "user", "content": "x"}])   # what the template adds unasked

    # 6. tool calls at the village's sampling settings, and seconds per turn (one row, as in play)
    lm.generate([rows], max_new=8, tools=tools)   # warm-up
    r["tool_calls"], ok_all, secs = {}, 0, []
    for name in STATES:
        rows, tools, _ = card_rows(lm, name)
        t0 = time.time()
        first = lm.generate([rows], max_new=120, sample=(TOOL_TEMP, TOOL_TOP_P), tools=tools, seed=0)[0]
        secs.append(time.time() - t0)
        outs = [first] + lm.generate([rows] * (N_SAMPLES - 1), max_new=120, sample=(TOOL_TEMP, TOOL_TOP_P), tools=tools, seed=1)
        calls, fails = [], []
        for o in outs:
            try:
                calls.append(parse(o["raw"], TOOLS))
            except ToolParseError as e:
                fails.append({"raw": o["raw"], "why": str(e)})
        ok_all += len(calls)
        r["tool_calls"][name] = {"valid": len(calls), "of": len(outs), "calls": [f"{n} {json.dumps(a, ensure_ascii=False)}" for n, a in calls],
                                 "failures": fails, "first_raw": first["raw"], "first_tokens": len(first["ids"])}
    r["tool_valid"], r["tool_of"] = ok_all, N_SAMPLES * len(STATES)
    r["turn_s"] = round(sum(secs) / len(secs), 2)

    # 7. speed
    t0 = time.time()
    g = lm.generate([chat], max_new=96)[0]
    r["tok_per_s"] = round(len(g["ids"]) / (time.time() - t0), 1)
    r["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    r["summary"] = (f"{key}: {r['vram_gb']} GB resident + {r['head_gb']} GB output matrix while active, "
                    f"{r['sites']} sites x {r['inter']} neurons, push in=out to "
                    f"{r['push']['in_vs_out_rel']:.1%}, tool calls {ok_all}/{r['tool_of']}, {r['turn_s']} s/turn, "
                    f"{r['tok_per_s']} tok/s, native tools {native}")
    record(key, r)
    print(r["summary"])
    print("dose check (moved / dose):", doses, "| push:", r["push"])
    for name, t in r["tool_calls"].items():
        print(f"  [{name}] {t['valid']}/{t['of']}:", "; ".join(t["calls"][:4]))
        for f in t["failures"][:2]:
            print("     FAIL", f["why"], "|", repr(f["raw"][:200]))


VERDICT = {"type": "object", "properties": {
    "valence": {"type": "number", "minimum": -1, "maximum": 1}, "intensity": {"type": "number", "minimum": 0, "maximum": 1},
    "affinity_change": {"type": "number", "minimum": -1, "maximum": 1}, "memory": {"type": "string", "maxLength": 160}},
    "required": ["valence", "intensity", "affinity_change", "memory"], "additionalProperties": False}


def orch_check(orch):
    """A schema-constrained verdict, a batch on the parallel slots, and first-token log-probabilities (the judge's
    expected-value scores are read from those later)."""
    q = ('Transcript:\nAda: "Good morning! I cooked too much soup, would you like some?"\nBo: "Oh, thank you. I was '
         'getting hungry."\nAda gave Bo a meal.\n\nHow did this go for Bo? Answer as JSON.')
    t0 = time.time()
    one = orch.chat(q, schema=VERDICT, max_tokens=120)
    t1 = time.time()
    many = orch.chat_many([q] * 8, schema=VERDICT, max_tokens=120)
    t2 = time.time()
    lp = orch.chat("Rate how friendly this line is from 0 to 9. Line: \"Get lost.\" Answer with one digit only.",
                   max_tokens=2, top_logprobs=10)
    top = [(t["token"], round(t["logprob"], 2)) for t in lp["logprobs"][0]["top_logprobs"]] if lp["logprobs"] else []
    return {"verdict": one["json"], "verdict_s": round(t1 - t0, 2), "batch8_s": round(t2 - t1, 2),
            "batch_all_parsed": all("json" in m for m in many), "digit_text": lp["text"], "digit_top_logprobs": top}


def orch():
    from village.models.orchestrator import Orchestrator
    before = smi_used_mb()
    o = Orchestrator().start()
    r = {"vram_gb": round((smi_used_mb() - before) / 1024, 2), "load_s": round(o.load_s, 1),
         "ctx_per_slot": o.ctx_per_slot, "slots": o.slots, **orch_check(o)}
    r["vram_after_calls_gb"] = round((smi_used_mb() - before) / 1024, 2)
    r["summary"] = f"orchestrator: {r['vram_after_calls_gb']} GB, verdict {r['verdict_s']} s, batch of 8 {r['batch8_s']} s"
    o.stop()
    record("orchestrator", r)
    print(json.dumps(r, indent=1, ensure_ascii=False))


def village(keys):
    """Six villagers and the orchestrator loaded together, one scheduler lock, then one turn each on a nearly full
    8k-token context: the peak VRAM the village can reach."""
    import threading
    from village.models.orchestrator import Orchestrator
    gate = threading.RLock()
    base = smi_used_mb()
    r = {"species": keys, "villagers": {}}
    o = Orchestrator(gate).start()
    r["orchestrator_gb"] = round((smi_used_mb() - base) / 1024, 2)
    lms = []
    for k in keys:
        lm = LM(k, gate).load()
        lms.append(lm)
        r["villagers"][k] = {"vram_gb": round(lm.vram_gb, 2), "head_gb": round(lm.head_gb, 2)}
    lms[0]._wake()   # at rest one villager is always the active one
    r["loaded_gb_torch"] = round(torch.cuda.memory_allocated() / 2 ** 30, 2)
    r["loaded_gb_smi_total"] = round(smi_used_mb() / 1024, 2)
    r["other_processes_gb"] = round(base / 1024, 2)
    # handing the turn from one villager to the next: the output matrix swap
    swaps = []
    for lm in lms * 3:
        torch.cuda.synchronize()
        t0 = time.time()
        with gate:
            lm._wake()
        torch.cuda.synchronize()
        swaps.append((time.time() - t0) * 1000)
    r["turn_handover_ms"] = {"median": round(sorted(swaps)[len(swaps) // 2], 1), "max": round(max(swaps), 1)}
    filler = "Day 0: You walked to the garden and gathered vegetables. Ada said hello at the well.\n"
    for lm in lms:
        torch.cuda.reset_peak_memory_stats()
        rows, tools, _ = card_rows(lm, "greeted")
        t0 = time.time()
        g = lm.generate([rows], max_new=120, sample=(TOOL_TEMP, TOOL_TOP_P), tools=tools, seed=0)[0]
        short_s = time.time() - t0
        # the same turn with the context filled to ~7.6k tokens
        per = len(lm.tok(filler, add_special_tokens=False).input_ids)
        room = lm.ctx - 160 - g["n_prompt"]
        long_rows = [rows[0], {"role": "user", "content": "Memories:\n" + filler * (room // per) + "\n" + rows[1]["content"]}]
        t0 = time.time()
        g2 = lm.generate([long_rows], max_new=120, sample=(TOOL_TEMP, TOOL_TOP_P), tools=tools, seed=0)[0]
        long_s = time.time() - t0
        try:
            call = parse(g2["raw"], TOOLS)
        except ToolParseError as e:
            call = f"unparsed: {e}"
        r["villagers"][lm.key].update(turn_s=round(short_s, 2), prompt_tokens=g["n_prompt"], full_ctx_turn_s=round(long_s, 2),
                                      full_ctx_tokens=g2["n_prompt"], full_ctx_call=str(call),
                                      peak_gb_torch=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        torch.cuda.empty_cache()
    r["orch_with_all_loaded"] = orch_check(o)
    r["peak_gb_torch"] = max(v["peak_gb_torch"] for v in r["villagers"].values())
    r["peak_gb_smi_total"] = round(smi_used_mb() / 1024, 2)
    r["free_at_rest_gb"] = round((32607 / 1024) - r["loaded_gb_smi_total"], 2)
    r["summary"] = (f"six + orchestrator: {r['loaded_gb_torch']} GB villagers + {r['orchestrator_gb']} GB orchestrator at rest, "
                    f"peak {r['peak_gb_torch']} GB (villagers, one full 8k context), turn handover {r['turn_handover_ms']['median']} ms; "
                    f"card total at rest {r['loaded_gb_smi_total']} GB")
    o.stop()
    record("village", r)
    print(json.dumps(r, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    mode = sys.argv[1]
    {"species": lambda: species(sys.argv[2]), "orch": orch, "village": lambda: village(sys.argv[2:])}[mode]()
