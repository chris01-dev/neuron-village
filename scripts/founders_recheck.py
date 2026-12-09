"""Do the founders, as seeded, still act through tools on the world card as it is now?

    uv run python scripts/founders_recheck.py [name ...]

The card and the tool list change when the world grows (new places, new things to do). A founder's personality was
made on the card of its day; this runs the tool check (world.spoken.tool_check: valid calls, and fitting ones against
the plain species on the same card) for each founder on today's card and prints one line each.
"""
import os
import sys

sys.path.insert(0, ".")

from village.genetics.founders import load_config
from village.models.lm import LM
from village.steering.bias import Bias
from village.world.spoken import tool_check

FOUNDERS = os.path.join("data", "founders")

if __name__ == "__main__":
    want = sys.argv[1:]
    for f in load_config()["founders"]:
        name, key = f["name"], f["species"]
        if want and name not in want:
            continue
        path = os.path.join(FOUNDERS, name)
        if not os.path.exists(path + ".json"):
            print(f"{name}: no founder file", flush=True)
            continue
        lm = LM(key).load()
        bias = Bias.load(path)
        bias.apply(lm)
        r = tool_check(lm, n=3)
        print(f"{name} ({key}): {'ok' if r['ok'] else 'NOT ok'}, valid {r['valid']}/{r['of']}, fitting {r['fitting']}/{r['of']} "
              f"(plain {r['plain_fitting_rate']}), tools {r['tools']}", flush=True)
        for t in r["lines"][:3]:
            print("    said:", t[:140], flush=True)
        lm.unload()
