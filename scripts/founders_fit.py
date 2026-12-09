"""Turns a founder's personality down until it acts fittingly on the world card as it is now.

    uv run python scripts/founders_fit.py <name> [<name> ...]

When the world grows (more tools, a longer card) a founder made on the earlier card can stop acting fittingly at
full strength (scripts/founders_recheck.py shows which). This tries the saved founder at 0.8, 0.65, 0.5, 0.4 and 0.3
of its doses and saves the strongest that passes the tool check; the change is logged with the founder.
"""
import os
import sys

sys.path.insert(0, ".")

from village.genetics.founders import load_config
from village.models.lm import LM
from village.steering.bias import Bias
from village.world.spoken import tool_check
from village.world.tools import TOOLS

if __name__ == "__main__":
    species = {f["name"]: f["species"] for f in load_config()["founders"]}
    for name in sys.argv[1:]:
        lm = LM(species[name]).load()
        path = os.path.join("data", "founders", name)
        full = Bias.load(path)
        for f in (0.8, 0.65, 0.5, 0.4, 0.3):
            b = full.copy()
            b.scale(f, {"kind": "founder", "origin": "scaled", "why": f"the world card grew to {len(TOOLS)} tools: x{f} of the saved doses acts fittingly again"})
            b.apply(lm)
            r = tool_check(lm, n=3)
            print(f"{name} x{f}: {'ok' if r['ok'] else 'NOT ok'} valid {r['valid']}/{r['of']} fitting {r['fitting']}/{r['of']} (plain {r['plain_fitting_rate']}) {r['tools']}", flush=True)
            if r["ok"]:
                for t in r["lines"][:2]:
                    print("    said:", t[:150], flush=True)
                b.save(path)
                print(f"{name}: saved at x{f}", flush=True)
                break
        else:
            print(f"{name}: nothing passed; left as it was", flush=True)
        lm.unload()
