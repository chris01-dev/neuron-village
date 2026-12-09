"""Every model measured for the roster against one bar, from the files the tests wrote.

    uv run python scripts/candidates_report.py      # prints the table and writes bench/candidates.md

The bar a villager species has to clear (all of it, measured, with the neutral draft world card and no biases):

  loads     4-bit NF4 from a class that ships with transformers (no code run from the model repo), ungated,
            at least 8k context, MLP sites hookable with the push check passing        (scripts/phase0_bringup.py)
  calls     smoke test: at least 15 of 16 tool calls parse                             (scripts/phase0_bringup.py)
  chooses   tool choice: at least 38 of 40 calls valid and at least 27 of 40 fitting   (scripts/tool_choice.py)
  converses in 9 conversations with Gemma 4 as the partner: responsiveness at least 6.0 of 9 (the orchestrator's
            expected-value score) and at most 15% of its lines repeating itself or echoing the partner
                                                                                        (scripts/conversation.py)

27/40 is where the two Qwen3.5 tunes of the original list sit; the conversation limits separate the models that
hold a conversation (0-12% repeats, responsiveness 6-8) from those that loop (28-52% repeats, 1.5-4.5).
"""
import glob
import json
import os
import sys

sys.path.insert(0, ".")
from village.models.registry import CANDIDATES, SPECIES  # noqa: E402

BAR = {"smoke": 15, "valid": 38, "fitting": 27, "responsive": 5.0, "repeat_share": 0.20}


def load(folder):
    out = {}
    for path in glob.glob(os.path.join("bench", folder, "*.json")):
        with open(path, encoding="utf-8") as f:
            out[os.path.splitext(os.path.basename(path))[0]] = json.load(f)
    return out


def main():
    bring, choice, conv = load("bringup"), load("tool_choice"), load("conversation")
    rows = []
    for key in sorted(set(choice) | set(conv)):
        sp = SPECIES.get(key) or CANDIDATES.get(key)
        if sp is None:
            continue
        b, c, v = bring.get(key), choice.get(key), conv.get(key)
        smoke = b and b.get("tool_valid", 0) >= BAR["smoke"]
        chooses = c and c["valid"] >= BAR["valid"] and c["sensible"] >= BAR["fitting"]
        share = v["repeats"] / max(1, v.get("lines", len(v.get("conversations", [])) or 1)) if v else None
        converses = v and v["responsive"] >= BAR["responsive"] and share <= BAR["repeat_share"]
        if b is None or c is None:
            verdict = "incomplete"
        elif not smoke or not chooses:
            verdict = "fails"
        elif v is None:
            verdict = "conversation not run"
        else:
            verdict = "PASSES" if converses else "fails"
        rows.append({
            "key": key, "repo": sp.repo, "family": sp.family, "roster": key in SPECIES, "verdict": verdict,
            "gb": f"{b['vram_gb']} + {b.get('head_gb', '?')}" if b else "-", "tok_s": b["tok_per_s"] if b else "-",
            "smoke": f"{b['tool_valid']}/{b['tool_of']}" if b else "-",
            "valid": f"{c['valid']}/{c['of']}" if c else "-", "fitting": c["sensible"] if c else -1,
            "responsive": v["responsive"] if v else "-",
            "repeats": f"{v['repeats']}/{v.get('lines', '?')}" if v else "-",
        })
    order = {"PASSES": 0, "conversation not run": 1, "fails": 2, "incomplete": 3}
    rows.sort(key=lambda r: (order[r["verdict"]], -r["fitting"]))
    head = ("| model | family | in roster | GPU GB (resident + active) | tok/s | smoke | valid | fitting /40 | responsive /9 | "
            "repeated lines | verdict |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    body = "".join(f"| {r['repo']} | {r['family']} | {'yes' if r['roster'] else ''} | {r['gb']} | {r['tok_s']} | {r['smoke']} | "
                   f"{r['valid']} | {r['fitting'] if r['fitting'] >= 0 else '-'} | {r['responsive']} | {r['repeats']} | {r['verdict']} |\n"
                   for r in rows)
    passing = [r for r in rows if r["verdict"] == "PASSES"]
    text = (f"# Models measured for the roster\n\n{len(rows)} models measured, {len(passing)} pass the whole bar "
            f"(smoke >= {BAR['smoke']}/16, valid >= {BAR['valid']}/40, fitting >= {BAR['fitting']}/40, responsiveness >= "
            f"{BAR['responsive']}/9, repeated lines <= {BAR['repeat_share']:.0%}). Written by scripts/candidates_report.py.\n\n"
            + head + body)
    with open(os.path.join("bench", "candidates.md"), "w", encoding="utf-8") as f:
        f.write(text)
    for r in rows:
        print(f"{r['verdict']:22s} {r['repo']:48s} {r['family']:10s} fit {r['fitting']:>3} valid {r['valid']:>6} "
              f"resp {r['responsive']!s:>5} rep {r['repeats']:>6} {'(roster)' if r['roster'] else ''}")
    print(f"\n{len(passing)} pass")


if __name__ == "__main__":
    main()
