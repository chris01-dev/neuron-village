"""Bring-up of the village setting (world.spoken) on each species, with no bias.

    uv run python scripts/phase3_spoken_check.py [species ...]

Per species: how it begins a `talk` call (read from a call it makes itself), three lines it says when the call is
begun for it, a target line written the way it would have written it, and how it acts through tools from scratch
(valid and fitting calls on the twelve situations). Results: bench/world/spoken_<species>.json.
"""
import json
import os
import sys

sys.path.insert(0, ".")

from village.models.lm import LM
from village.models.registry import STARTING_SIX
from village.world.spoken import OBS_LINES, Spoken, act, scaffold


def main(keys):
    os.makedirs(os.path.join("bench", "world"), exist_ok=True)
    for key in keys or STARTING_SIX:
        lm = LM(key).load()
        sc, frame = scaffold(lm), Spoken()
        lines = OBS_LINES[1:4]
        gen = lm.generate([frame.row(lm, p) for p in lines], max_new=64)
        said = [frame.said(lm, g) for g in gen]
        target = lm.tok.decode(frame.target_ids(lm, 'Oh, "that" old thing? Fine.'), skip_special_tokens=False)
        r = act(lm, n=5)
        rep = {"species": key, "begins": sc["head_text"], "ends": sc["tail"], "json": sc["json"], "closer": sc["closer"],
               "head_tokens": len(sc["head"]), "prompt_tokens": len(frame.row(lm, lines[0])),
               "said": dict(zip(lines, said)), "raw": [g["raw"][:200] for g in gen], "a_target_as_written": target,
               "valid": r["valid"], "fitting": r["fitting"], "of": r["of"], "tools": r["tools"]}
        with open(os.path.join("bench", "world", f"spoken_{key}.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)
        print(f"{key}: begins {sc['head_text']!r} | ends {sc['tail']!r} | json {sc['json']} | valid {r['valid']}/{r['of']}, fitting {r['fitting']}/{r['of']}")
        for p, s, g in zip(lines, said, gen):
            print(f"    {p!r} -> {s!r}   [raw {g['raw'][:90]!r}]")
        print(f"    a target as written: {target!r}", flush=True)
        lm.unload()
        del lm


if __name__ == "__main__":
    main(sys.argv[1:])
