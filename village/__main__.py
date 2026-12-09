"""Run the village.

    uv run python -m village                     the village "main" in the browser (resumes its save if there is one)
    uv run python -m village --fresh             start over from the founders
    uv run python -m village --name test2        another village, kept under data/runs/test2
    uv run python -m village --headless 48       no browser: 48 game hours, then save and exit
    uv run python -m village --no-genetics / --no-neurons / --no-woc / --plain     switches for experiments
"""
import argparse
import sys


def main():
    p = argparse.ArgumentParser(prog="village")
    p.add_argument("--name", default="main")
    p.add_argument("--fresh", action="store_true", help="start over even if a save exists")
    p.add_argument("--headless", type=float, default=0.0, metavar="HOURS", help="run this many game hours without a browser")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-genetics", action="store_true")
    p.add_argument("--no-neurons", action="store_true", help="verdicts and memories, but experience changes no neurons")
    p.add_argument("--no-woc", action="store_true", help="the genetic algorithm without the Wisdom of Crowds consensus")
    p.add_argument("--plain", action="store_true", help="founders start with no bias at all")
    a = p.parse_args()

    from .runtime import Runtime
    rt = Runtime(a.name, fresh=a.fresh, neurons=not a.no_neurons, genetics=not a.no_genetics, woc=False if a.no_woc else None,
                 plain=a.plain, seed=a.seed).start()
    if a.headless:
        rt.run(a.headless, each_hour=lambda r: print(r.village.world.time_text(), flush=True))
        rt.close()
        return 0
    import uvicorn

    from .web.server import create_app
    app = create_app(rt)
    print(f"Neuron Village: http://127.0.0.1:{a.port}  (the village starts paused: press play)", flush=True)
    try:
        uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    finally:
        app.state.sim.stop = True
        rt.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
