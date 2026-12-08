# Neuron Village

A pixel-art village of small language models whose personalities live in their neurons, change
through experience, and are inherited.

Six small models ("villagers", from eight species) share a top-down village. They have needs, use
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
uv run python scripts/download_models.py        # eight species (transformers weights) + the orchestrator GGUF
```

The orchestrator runs in llama.cpp. Put a CUDA build of `llama-server` in `bin/llama/`
(the build used here: `b13082`, `llama-*-bin-win-cuda-13.5-x64.zip` plus the matching `cudart` zip
from the llama.cpp releases page).

## Bring-up checks

```powershell
uv run python scripts/phase0_bringup.py species gemma      # one species: load, hooks, dose, tool calls
uv run python scripts/phase0_bringup.py orch               # the orchestrator alone
uv run python scripts/phase0_bringup.py village qwen-dist hermes gemma ministral granite phi
uv run python scripts/tool_choice.py gemma                 # does it pick a fitting tool, not just a valid one
uv run pytest
```

Results are written to `bench/bringup/` and every run appends a line to `bench/history.jsonl`.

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
