# Neuron Village

A pixel-art village of small language models whose personalities live in their neurons, change through
experience, and are inherited.

Six small models ("villagers", from a roster of ten species) share a top-down village. They have needs, use
objects through tool calls and talk to each other. A larger orchestrator model watches every interaction, and
the system changes each villager's neurons according to how it went. Villagers can have offspring that act like
a mix of both parents, even across model families.

No villager is ever told who it is. Every villager receives the same neutral world card; what makes one grumpy
and another dreamy is a sparse set of neuron pushes, `{(site, neuron): dose}`, applied as a bias on its MLP
down projections. Click a villager and you see those neurons, and its last turn replayed token by token.

![The village](docs/screenshots/village.jpg)

![A villager's neurons](docs/screenshots/neurons.jpg)

`docs/SPEC.md` is the brief the project was built from, `docs/PLAN.md` the working plan, and
`docs/PROGRESS.md` the report: per phase what works, what was measured, what deviates from the brief and why,
and what did not work.

## What it does

- **Personality is a weight change.** A founder gets its persona once, offline: the orchestrator writes what
  such a character would say back to neutral lines, and imitation by contrast finds the neurons that make the
  villager's own spoken lines sound like that, while it keeps acting through tools. The seed text is then
  discarded; it never reaches the villager.
- **One neutral world card** for everyone: time, place, who is here, needs, recent events, a few memories.
  A test checks the template and the fully rendered prompt of every species for anything describing a manner.
- **Experience changes neurons.** After every conversation, gift or snub the orchestrator returns a verdict;
  a good experience steps the villager toward the state it was in and toward the other's manner, a bad one
  away. Every change is logged with its cause, and one that breaks a villager's language or its tool use is
  rolled back.
- **A shared space between model families.** 3,000 anchor lines read by every species give a common
  coordinate system; a persona written in it (the chromosome) can be expressed in any species.
- **Offspring.** Two villagers who like each other and both choose `propose_family` have a child: their
  chromosomes are crossed and mutated, expressed in the child's species, and the child is delivered only if a
  blind judge finds it takes after both parents.

## Setup

Windows, an NVIDIA GPU with 32 GB (built on an RTX 5090), Python through `uv`.

```powershell
uv sync
uv run python scripts/download_models.py        # the ten roster species (transformers weights) + the orchestrator GGUF
```

The orchestrator runs in llama.cpp. Put a CUDA build of `llama-server` in `bin/llama/`
(the build used here: `b13082`, `llama-*-bin-win-cuda-13.5-x64.zip` plus the matching `cudart` zip
from the llama.cpp releases page).

The anchor activations of the shared space are not in the repository (5 GB); make them once:

```powershell
uv run python scripts/phase2_shared_space.py capture
```

## Run the village

```powershell
uv run python -m village                 # http://127.0.0.1:8000 (resumes the saved village "main" if there is one)
uv run python -m village --fresh         # start over from the founders
uv run python -m village --headless 48   # no browser: 48 game hours, then save and exit
```

The village starts paused; press play. Switches for experiments: `--name <run>`, `--seed N`, `--plain` (founders
with no bias at all), `--no-neurons` (verdicts and memories, but experience changes no neurons),
`--no-genetics`, `--no-woc` (the genetic algorithm without the Wisdom of Crowds consensus).

A run lives in `data/runs/<name>/`: the world, memories, every villager's bias with its change log, running
baselines, lineage, the archive of retired villagers, and the full event log. Everything is resumable.

The founders in `data/founders/` were made with `scripts/phase3_founders.py seed` from the seeds in
`config/village.yaml`; edit the seeds or the species there and run it again to make your own.

To work on the page without a GPU: `uv run python scripts/dev_web.py` (scripted stand-ins, no models).

## The page

- The village on a 480 x 320 canvas at whole-number scale. Sprites are drawn in code: body shape from the
  species, colours and features from the chromosome, so a child visibly takes after its parents.
- **Villager**: needs, the personality readout (rated by the orchestrator from what the villager said; never
  shown to it), the chromosome as a heat strip, relationships, the change log ("after talking with Gruff:
  stepped toward Gruff's manner; 14 neurons ..."), memories.
- **View neurons**: the Neuron Explorer's 3D map in the village's pixel look. Layers run left to right along
  the residual stream; each MLP is a sheet of its neurons. Amber and magenta are the neurons the personality
  pushes up and down; cyan and violet are what fires unusually at each token of the villager's last turn.
- **Village**: who is expecting, the lineage with each child's resemblance to both parents, the consensus
  chromosome, fitness by day.
- **Log** and **Debug**: every event; click one for the exact prompt and raw output of that turn, or what the
  orchestrator was asked and answered.

## Checks and experiments

```powershell
uv run pytest                                                # world, memory, genetics, steering, rule 1 on the card
uv run python scripts/phase0_bringup.py species gemma        # one species: load, hooks, dose, tool calls
uv run python scripts/phase3_spoken_check.py                 # how each species speaks through a tool call
uv run python scripts/phase3_founders.py seed                # the founders; `apart` for the blind checks
uv run python scripts/phase3_breed.py Gruff Lull granite41   # a child outside the village, with the resemblance test
uv run python scripts/phase4_world.py card                   # the world card on every species
uv run python scripts/phase5_experience.py drift             # does experience move a villager toward a partner's manner
uv run python scripts/phase6_genetics.py day                 # a village day with experience and genetics, reported
uv run python scripts/phase8_experiments.py translation      # a persona translated into every other species
```

Every run writes to `bench/` and appends a line to `bench/history.jsonl`.

## Trying another model as a species

Every species in the roster passed one bar (stated in `scripts/candidates_report.py`; `bench/candidates.md`
lists every model measured against it, 11 of which pass). To measure another one, add a line to
`village/models/candidates.json` (`"key": {"repo": "...", "family": "..."}`, the family being one of the
adapters in `village/models/adapters.py`) and run:

```powershell
uv run python scripts/fetch.py <repo>                      # download weights, config, tokenizer
bash scripts/screen.sh <key>                               # loads, hooks, tool calls, tool choice
uv run python scripts/conversation.py <key>                # conversations with a partner of another family
uv run python scripts/conversation.py --partner qwen-dist <key>    # ... for a Gemma-family model
uv run python scripts/candidates_report.py                 # the table, pass or fail
```

## Layout

| path | what |
|---|---|
| `village/models/` | species registry, per-family adapters (MLP sites, chat template), the 4-bit runtime with hooks, the orchestrator client |
| `village/steering/` | reading and pushing neurons, the bias store, the judge, imitation by contrast, the light step for experience |
| `village/shared_space/` | anchor corpus and translation between species |
| `village/genetics/` | founders, probes, chromosomes, crossover, mutation, consensus, birth, the genetic algorithm in the village |
| `village/world/` | map, needs, tools, the world card, the scheduler, the spoken setting, experience |
| `village/memory/` | short-term and SQLite long-term memory, relationships |
| `village/web/` | the server and the browser front end |
| `village/runtime.py` | a village put together, saved and resumed |

## Data

The anchor corpus (`village/shared_space/anchors.jsonl`) contains 1,941 single utterances from
[SODA](https://huggingface.co/datasets/allenai/soda) (Kim et al., 2023), licensed CC BY 4.0, selected and
sorted into themes; the other 1,059 lines were written by the orchestrator model.
