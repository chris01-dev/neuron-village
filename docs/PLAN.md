# Plan

The working plan, phase by phase: what each phase has to deliver, what earlier phases found that it has
to deal with, and what is done. It exists so that the work can be picked up from a fresh start.

Read in this order: this file, then `PROGRESS.md` (what was measured so far and every deviation from the
brief), then the part of `SPEC.md` / `SPEC-addendum.md` the current phase names. `SPEC.md` is the brief,
verbatim; where this plan and the brief disagree, the brief wins unless `PROGRESS.md` records the deviation.

## Standing rules

From the brief (section 2), checked by tests where a test can check them:

1. Personality comes from weights only: no villager ever gets text describing or instructing its
   personality. One neutral world card for all, in the system role (so no vendor system prompt renders).
2. A persona is read from real free-running replies and real activations, never from a description.
3. One generation at a time: one scheduler lock (`gate`) shared by every `LM` and the orchestrator.
4. A personality change that breaks language is rolled back. Cheap scores propose; the judge decides.
5. Tool-calling turns sample at temperature 0.6, top_p 0.95 (`TOOL_TEMP`, `TOOL_TOP_P` in `lm.py`).

How the work is done:

- Phases in order, headless before graphics. **Stop and report at the end of every phase**: what works,
  what was measured, what changed from the plan and why, what did not work, said plainly.
- Decide by measurement. Every benchmark run appends a line to `bench/history.jsonl`.
- Comments record what was measured and why (the Neuron Explorer's style). Few dependencies, small modules.
- Commit and push regularly to `chris01-dev/neuron-village` (private). Commits carry the owner's identity
  only, no other attribution anywhere in the repo.
- Every species must pass the roster bar (`scripts/candidates_report.py`). A model whose code runs from its
  own repo is read first and loaded only at a pinned commit.

## Practical notes for this machine

- Windows, RTX 5090 (31.8 GiB), 64 GB RAM. Project folder: `C:\Users\502ch\neuron village` (with a space).
- `uv run python ...`. Set `PYTHONIOENCODING=utf-8` for anything that prints model text (cp1252 console).
- Orchestrator binary: `bin/llama/llama-server.exe` (not in git). Models: the Hugging Face cache.
- The Neuron Explorer (`C:\Users\502ch\neuron-explorer`, branch `persona-brain`) is read-only reference.
- Stray `llama-server.exe` processes hold 7.7 GB of VRAM: kill them if a run was interrupted.
- With six villagers and the orchestrator loaded about 8 GB of the card is free; offline work that needs
  large batches or gradients should load only the models it needs.

## Where things are

| path | what |
|---|---|
| `village/models/registry.py` | the roster (`SPECIES`, 10), `STARTING_SIX`, candidates, the bar's results |
| `village/models/adapters.py` | one `Family` per architecture: MLP sites, template options, tool format |
| `village/models/lm.py` | `LM`: 4-bit load, hooks, personality bias, generation, teacher-forced passes, the output-matrix swap |
| `village/models/orchestrator.py` | llama-server child process; `chat`, `chat_many`, `score` (expected-value judge) |
| `village/world/tools.py`, `toolcall.py` | the twelve tool schemas; the tolerant tool-call parser |
| `scripts/phase0_bringup.py`, `tool_choice.py`, `conversation.py`, `candidates_report.py`, `screen.sh`, `fetch.py` | the bar |
| `bench/` | every measurement; `bench/candidates.md` is the table of all models tried |
| `village/steering/` | `bias.py`, `judge.py`, `health.py`, `trials.py`, `frame.py` (the setting), `imitate.py` (the method, the frontier), `experience.py` (the light step) |
| `village/shared_space/space.py` | anchors, translation, the chromosome |
| `village/genetics/` | `founders.py`, `probes.py`, `chromosome.py`, `birth.py`, `life.py` (the GA in the village) |
| `village/world/` | `state.py`, `sim.py`, `card.py`, `rules.py`, `spoken.py` (the village setting, the check on acting), `experience.py`, `agents.py` |
| `village/runtime.py`, `village/__main__.py`, `village/web/` | a village saved and resumed; `python -m village`; the page |
| `data/founders/`, `data/runs/<name>/` | the founders' biases and probes; a run's whole state (not in git) |

## Phases

### 0. Bring-up: DONE

Ten species pass the bar; starting six `gemma, bolt, ministral, granite41, wepocket, qwen-agent`;
everything stays loaded with about 8 GB free. Details in `PROGRESS.md`.

### 1. Steering core: DONE

Brief: read and push neurons on every supported species; the bias store (section 4a). Addendum part A
lists what to port from the Explorer.

- [x] Input-side per-row push in the down-projection pre-hook (`side="in"`), next to the output-side path;
      the two agree per batch row on every architecture.
- [x] `next_logprobs`, `all_activations`, `full_activations` (`village/models/lm.py`).
- [x] Each neuron's natural range, built and cached per species (`village/steering/scale.py`,
      `data/cache/act_scale/`, not in git: rebuilt in about a minute per species).
- [x] The judge (`village/steering/judge.py`) and the loop check and health rule (`health.py`).
- [x] Teacher-forced log-probability with one push per batch row (`LM.forced(pushes=..., side=...)`).
- [x] Trials measured and cached in fixed-shape batches, and the scale tuner (`village/steering/trials.py`).
- [x] The bias store with bounded push and a change log (`village/steering/bias.py`).
- [x] Gemma's dose: per-site gain calibration at load, and a tighter per-site ceiling (`SITE_NORMED`).
- [x] `scripts/phase1_steering.py <key>`, results in `bench/steering/`.

Left for later phases: the tuner only steps down to x0.51 (three steps of x0.8), which was not enough for a
recipe sized for Qwen on Gemma, whose neurons' natural range is two to four times smaller in dose units.
Phase 3 should size first recipes per species (for example from the natural range) rather than use one dose
for all. The budget numbers `PER_SITE` and `TOTAL` are provisional until phase 3 measures the strongest
coherent level.

### 2. Shared space: DONE

Done as below, with "mix" coordinates instead of the brief's "profile" (measured: 0.85 against 0.59 across
architectures) and a ridge strength of 0.3 chosen on cross-architecture pairs. `space.Side(key)` gives
`encode`, `decode`, `chromosome`, `express`; `bench/shared_space/site_maps.json` has the matched sites.

Brief section 4c: anchor corpus (~3,000 short lines, ~24 themes, from a permissively licensed dialogue
dataset plus lines the orchestrator writes), each species reads every anchor as its own turn, centered mean
residual per site, ridge-regression translation between species, sites matched by relative depth and by
held-out translation quality, a quality report for every species pair.

Carry-over: six of the ten species are Qwen3.5-4B tunes with identical sites. Report same-architecture
pairs and cross-architecture pairs separately; the cross-architecture pairs are the real test.

### 3. Imitation by contrast, founders, family resemblance: DONE (twice)

Done first in plain chat as the brief describes, then again in the village's own setting, because chat-made
founders do not work in the village (PROGRESS, phase 3b). What stands now:

- **The setting** (`steering/frame.py`, `world/spoken.py`): a persona is made, read and judged as the line a
  villager says through `talk` on the full world card with the tools. How each species begins a `talk` call is
  read from a call it makes itself. Prompt sets are lines another villager says (observed 32, judged 3, held
  out 2, probes 30), all disjoint.
- **Acting is part of health** (`world.spoken.tool_check`): twelve world-card situations from scratch; at
  least 90% valid calls and three quarters of the plain species' share of fitting ones. Used for founders, in
  the birth test and in the experience check that rolls a villager back.
- **Founders** (`genetics/founders.py`): observe, score, one balanced recipe per depth band, then the frontier
  (`Imitation.frontier`): at each strength the judge reads the spoken lines and the villager's own calls are
  counted. Strength: the smallest share from 60% of the strongest coherent level up that shows the seed
  clearly. Up to two further steps of 32 neurons where one shows little.
- **Birth** (`genetics/birth.py`): each parent's part kept apart and weighed by the resemblance test; nurture
  by the same frontier; a newborn needs healthy probe lines and valid tool calls.
- The full three-tier run (`Imitation.run`) remains for chat and for the experiments that compare with it.

Carry-over: a manner costs some of what the villager does (PROGRESS 3c: the trade-off). Gemma-family species
take a manner only weakly. A backward pass over one world-card row peaks at 17 GB on the Qwen-family models:
gradient passes run one row at a time and the orchestrator runs with two slots during seeding.

### 4. Headless world: DONE

Brief sections 7 and 8: tile map, needs, the twelve tools, turn scheduler, bounded conversations, memory
(short-term, SQLite long-term, relationships, sleep summaries), loop prevention; the world card from one
template, with the test that it is identical across villagers and free of personality words, run on the
fully rendered prompt of every species.

Built: `world/state.py`, `sim.py`, `card.py`, `rules.py`, `agents.py`, `memory/store.py`,
`scripts/phase4_world.py`, `tests/test_world.py`.

### 5. Experience changes neurons: DONE

Brief section 6: orchestrator verdicts (schema-constrained; clamp the numbers, the grammar does not),
reinforcement, influence, no decay but a bounded total, language check with rollback, every change logged
with its cause; the personality readout for display. Uses the light size of the method (addendum part B):
a few seconds per interaction at most.

Built: `steering/experience.py` (the light step), `world/experience.py` (verdicts, memories, the check and
rollback, sleep summary, readout), `scripts/phase5_experience.py`, `tests/test_experience.py`.

### 6. Genetics in the village: DONE

Brief section 5: chromosome from the current bias in the shared space, fitness, pairing through
`propose_family`, crossover, mutation, the Wisdom-of-Crowds consensus (switchable), premature-convergence
guard, gestation spread over a village day, birth, retirement, species swap without stalling the village.

Built: `genetics/life.py`, `village/runtime.py` (a village that is saved and resumed), `python -m village`,
`scripts/phase6_genetics.py`, `tests/test_life.py`.

Carry-over: nobody proposes by itself, so the village pairs the two who like each other most after
`arrange_after_days`; some founders neglect their needs (fitness shows it); Granite takes a child's persona
badly as a third species, the Qwen tunes take it well.

### 7. Graphics and panels: DONE

Brief section 9, plus the request made with the brief: the Neuron Explorer's visualizer adapted to the
pixel style, so clicking a villager shows its neurons.

Built: `web/server.py`, `web/looks.py`, `web/static/` (`village.js`, `sprites.js`, `neurons.js`),
`scripts/dev_web.py` (the page with scripted villagers, no GPU).

### 8. Experiments and README: DONE (one experiment reduced)

Brief section 10: headless mode with seeds and full logs; translation quality and the behavior test;
inheritance three ways (nature only, nurture only, both) against an unrelated control; GA with and without
Wisdom of Crowds; the rule check that unbiased villagers of one species are indistinguishable.

Built: `scripts/phase8_experiments.py` (translation, rule check, inheritance table, the GA with and without
the consensus on the operators only).

## What is left

Nothing of the brief's phases is unbuilt. Open, in the order it would be worth doing:

1. The GA with and without the consensus in the village itself (days of GPU time: `python -m village
   --headless N --seed S` against the same with `--no-woc`).
2. Pip: the prankster's seed on another species, or another seed on WePocket (`config/village.yaml`, then
   `scripts/phase3_founders.py seed Pip`).
3. Founders that keep themselves fed: the check on acting sees twelve situations, not an ordinary day.
4. More births, more runs: every number in PROGRESS is one run.
