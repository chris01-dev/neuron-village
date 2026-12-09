# Neuron Village

A pixel-art village of small language models whose personalities live in their neurons, change
through experience, and are inherited.

Six small models ("villagers", from a roster of ten species) share a top-down village. They have needs, use
objects through tool calls and talk to each other. A larger orchestrator model watches every
interaction, and the system changes each villager's neurons according to how it went. Villagers can
have offspring that act like a mix of both parents, even across model families.

No villager is ever told who it is. Every villager receives the same neutral world card; what makes
one sunny and another grumpy is a sparse set of neuron pushes, `{(site, neuron): dose}`, applied as a
bias on its MLP down projections.

The project is being built in phases (see `docs/SPEC.md`). `docs/PROGRESS.md` records what each
phase measured, what deviates from the plan, and what did not work.

## Setup

Windows, an NVIDIA GPU with 32 GB (built on an RTX 5090), Python through `uv`.

```powershell
uv sync
uv run python scripts/download_models.py        # the ten roster species (transformers weights) + the orchestrator GGUF
```

The orchestrator runs in llama.cpp. Put a CUDA build of `llama-server` in `bin/llama/`
(the build used here: `b13082`, `llama-*-bin-win-cuda-13.5-x64.zip` plus the matching `cudart` zip
from the llama.cpp releases page).

## Bring-up checks

```powershell
uv run python scripts/phase0_bringup.py species gemma      # one species: load, hooks, dose, tool calls
uv run python scripts/phase0_bringup.py orch               # the orchestrator alone
uv run python scripts/phase0_bringup.py village gemma bolt ministral granite41 wepocket qwen-agent
uv run pytest
```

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

Results are written to `bench/` and every run appends a line to `bench/history.jsonl`.

## Layout

| path | what |
|---|---|
| `village/models/` | species registry, per-family adapters (MLP sites, chat template), the 4-bit runtime with hooks, the orchestrator client |
| `village/steering/` | reading and pushing neurons, the bias store, imitation by contrast |
| `village/shared_space/` | anchor corpus and translation between species |
| `village/genetics/` | chromosomes, crossover, mutation, consensus, births |
| `village/world/` | map, needs, tools, scheduler |
| `village/memory/` | short-term and SQLite long-term memory, relationships |
| `village/web/` | the browser front end |

## Data

The anchor corpus (`village/shared_space/anchors.jsonl`) contains 1,941 single utterances from
[SODA](https://huggingface.co/datasets/allenai/soda) (Kim et al., 2023), licensed CC BY 4.0, selected and
sorted into themes; the other 1,059 lines were written by the orchestrator model.
