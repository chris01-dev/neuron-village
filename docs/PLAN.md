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

### 3. Imitation by contrast, founders, family resemblance (the riskiest phase)

Brief sections 4b, 4d, 5 (birth steps 3-6); addendum part B is the method in full (scoring, rankings,
recipe grid, three tiers, tuning and pruning, optional gradient refinement; a full and a light size).
Port the Explorer's persona method (`explorer/brain_persona.py`). Seed six founders from the editable
seed list, accept by the judge, set strength to about 60% of the strongest coherent level, check a blind
judge can tell the six apart. Then breed two founders within an architecture and across architectures
and run the family resemblance test.

**If cross-architecture children cannot pass the resemblance test, stop and report before building the
world.**

Carry-over: gradient attribution needs autograd through 4-bit models (the hook has the float32 offset
path, `LM._goff`; not yet exercised). Same-family pairs echo each other in conversation, which may show up
as inflated resemblance between same-architecture parents: keep the unrelated-villager control.

### 4. Headless world

Brief sections 7 and 8: tile map, needs, the twelve tools, turn scheduler, bounded conversations, memory
(short-term, SQLite long-term, relationships, sleep summaries), loop prevention; the world card from one
template, with the test that it is identical across villagers and free of personality words, run on the
fully rendered prompt of every species.

Carry-over: the draft card makes several species call `look` first; check the real card against
`scripts/tool_choice.py`. How speech is reported matters ('Ada said to you: "..."'). A closing statement
ends a conversation naturally; a question usually gets an answer. S5-nano needs the neutral tool block.

### 5. Experience changes neurons

Brief section 6: orchestrator verdicts (schema-constrained; clamp the numbers, the grammar does not),
reinforcement, influence, no decay but a bounded total, language check with rollback, every change logged
with its cause; the personality readout for display. Uses the light size of the method (addendum part B):
a few seconds per interaction at most.

### 6. Genetics in the village

Brief section 5: chromosome from the current bias in the shared space, fitness, pairing through
`propose_family`, crossover, mutation, the Wisdom-of-Crowds consensus (switchable), premature-convergence
guard, gestation spread over a village day, birth, retirement, species swap without stalling the village.

### 7. Graphics and panels

Brief section 9, plus the request made with the brief: the Neuron Explorer's visualizer adapted to the
pixel style, so clicking a villager shows its neurons (`explorer/static/map3d.js`, `live.js` are the
reference; `LM.generate(on_trace=...)` already yields per-token activations).

### 8. Experiments and README

Brief section 10: headless mode with seeds and full logs; translation quality and the behavior test;
inheritance three ways (nature only, nurture only, both) against an unrelated control; GA with and without
Wisdom of Crowds; the rule check that unbiased villagers of one species are indistinguishable.
