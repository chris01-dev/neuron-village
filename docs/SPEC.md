# Task: build "Neuron Village", a pixel-art village of small language models whose personalities live in their neurons, change through experience, and are inherited

This is the project brief, kept verbatim. `SPEC-addendum.md` adds detail to section 4b.
`PROGRESS.md` records what each phase measured and where the build deviates from this plan.

It builds on the LCT Neuron Explorer V5 (`explorer/runtime.py`, `explorer/brain.py`, and the
"persona" brain method on its `persona-brain` branch: rank neurons by an activation contrast,
build recipes from many small pushes, verify with free-running text and a judge).

Machine: Windows, RTX 5090 (32 GB). Everything must run on it. Long offline builds and
benchmarks are fine. The live village must feel responsive: a villager's turn should take
seconds, not minutes.

This is a large project with research risk. Build it in the phases of section 11, headless
before graphics, and stop to report at the end of each phase.

## 1. What it is

Six small language models live in a top-down pixel village. They have needs (food, sleep,
company, play), walk around, use objects through tool calls, and talk to each other. A larger
orchestrator model watches. After every interaction it decides how the experience went for
each villager, and the system changes that villager's neurons accordingly. The change is
permanent. Villagers can have offspring. A child acts like a mix of both parents, including
what the parents became during their lives, even when the parents and the child are
different model families. One parent is retired to make room.

## 2. Rules that must hold

1. Personality comes from weights only. In the running village no villager ever receives a
   system prompt or any other text that describes or instructs its personality. Every
   villager gets the same neutral "world card" (how the village works, the tools, its
   current state and memories), built from one template. Add a test that the template is
   identical across villagers apart from state fields, and that it contains no personality
   words. The only place a persona description exists at all is founder seeding (4d), which
   happens once, offline, before the village starts.
2. A persona is defined by how a villager acts with its current weights. Whenever one
   villager's persona has to be read, compared or passed on, use its real free-running
   replies and its real activations, never a description of it.
3. One generation at a time. All six villagers and the orchestrator stay loaded, and a single
   scheduler lock guarantees that only one model is generating at any moment.
4. A personality change that breaks a villager's language is rolled back. Cheap scores may
   propose; only free-running text read by the judge decides.
5. Tool-calling turns sample at temperature 0.6 and top_p 0.95.

## 3. Models and memory budget

Orchestrator / neuron selector: `google/gemma-4-12B-it-qat-q4_0-gguf`, run through
llama.cpp (`llama-server` as a child process is the simplest on Windows), with JSON-schema
constrained output. It never needs hooks, so GGUF is right for it.

Villagers, six loaded at once, chosen from these eight "species":

- khazarai/Qwen3.5-4B-Agentic-Coding
- empero-ai/Qwen3.8-4B-Distill
- NousResearch/Hermes-3-Llama-3.2-3B
- microsoft/Phi-4-mini-reasoning (GGUF by unsloth)
- google/gemma-4-E4B-it (chosen as a strong conversationalist with native function calling;
  if it does not fit the memory budget or cannot be hooked, use google/gemma-3-4b-it)
- mistralai/Ministral-3-3B-Instruct-2512 (BF16 repo)
- ibm-granite/granite-4.0-micro
- HuggingFaceTB/SmolLM3-3B (GGUF by ggml-org)

Important: GGUF through llama.cpp cannot expose or push individual neurons. Load villagers
from the original Hugging Face weights with transformers, quantized to 4-bit (bitsandbytes
NF4), so forward hooks work and each model costs about the same VRAM as its Q4 GGUF. Resolve
the exact non-GGUF repo for each entry and confirm it.

Expected budget, to be measured, not trusted: six villagers at roughly 3 GB each, the
orchestrator at roughly 8 GB, leaving a few GB for one active context. Give each villager an
8k-token context. Record peak VRAM with everything loaded.

Phase 0 bring-up, per model: it loads in 4-bit; its MLP blocks have a hookable point where
individual neuron activations can be read and pushed (the input of the down projection, as in
`runtime.py`); a tool-call smoke test passes at the sampling settings above. The families
differ, so write a small adapter per family that lists the model's "MLP sites" and do not
assume every family is laid out like Qwen: Phi uses a fused gate/up projection, and Gemma 4
E4B and Ministral 3 are multimodal, so load only what text needs and measure Gemma's real
footprint (its embedding tables are large). Report any model that cannot be supported and
continue with the rest.

## 4. Building blocks

### 4a. Personality is a weight change

Pushing neuron n by a constant is exactly the same as adding `dose * W_down[:, n]` to that
MLP's output, so a villager's whole personality is one bias vector per MLP site. Store it
sparsely as `{(site, neuron): dose}` per villager, apply it as a bias on the down
projection, and save it to disk. Use the dose unit from the existing project (fractions of
the site's median residual norm).

### 4b. One primitive: imitation by contrast

Everything that changes a personality uses the same operation. Given a learner model and a
set of target replies (text), move the learner's neurons so that it acts more like the
targets:

1. Run the target replies through the learner as if they were its own turns, and run the
   learner's own replies to the same prompts. Capture mean neuron activations and the
   per-site residual over reply tokens for both.
2. The difference gives a direction per site and, per neuron, how consistently it differs
   and how well its write direction points along that direction. Rank neurons by that (and by
   gradient attribution where it helps) and build many small pushes, never a few large ones.
3. Verify in three tiers. Paper score: how much more likely the learner now finds the target
   replies than before. Rollout: free-running replies, loop check, naturalness. Judge: the
   orchestrator reads the free-running replies.

Because targets are text, this works between any two model families regardless of tokenizer
or architecture.

### 4c. A shared space between model families

Different species have different layers and neurons, so neurons cannot be compared directly.
Build a shared coordinate system offline, once:

- An anchor corpus of about 3,000 short lines of speech in many voices, moods and
  situations (from a permissively licensed dialogue dataset plus lines the orchestrator
  writes), clustered into about 24 themes such as greeting, comfort, conflict, humour, food,
  refusal.
- Each species reads every anchor as its own turn. Save the centered mean residual per site.
  This is ordinary text passed through the model, not a persona prompt.
- A direction in one species is described by how it lines up with each anchor's activation.
  That list of numbers means the same thing in every species, so it can be decoded in another
  species by solving for the direction with the same anchor profile (ridge regression). This
  is a learned linear translation between two models' activation spaces. Match sites between
  species by relative depth and by which pairing translates best on held-out anchors.
- Report translation quality for every species pair on held-out anchors. Expect some pairs
  to be weak.

Background reading: "Relative representations enable zero-shot latent space communication"
(arXiv 2209.15430) and "Activation Space Interventions Can Be Transferred Between Large
Language Models" (arXiv 2503.04429).

### 4d. Founders

Start with six different species, each given a distinct base persona by an initial steering
before the village begins. Seeds, one per founder, editable in a config file:

- sunny, chatty optimist who finds everything exciting
- shy, gentle worrier who speaks softly and apologizes a lot
- grumpy, blunt grumbler with a soft spot they try to hide
- endlessly curious tinkerer who answers with more questions
- playful prankster who teases and jokes about everything
- calm, dreamy daydreamer who speaks slowly and poetically

Seeding uses the same primitive as everything else (4b), so the villager is never told its
persona:

1. The orchestrator, which is given the seed, writes replies in that voice to about 30
   neutral prompts. Those replies are the targets.
2. Imitation by contrast moves the founder's neurons toward the targets, with the full
   three-tier check.
3. Accept a founder when, with no prompt at all, the judge scores its free-running replies
   as clearly showing the seed, its language check passes, and a blind judge can tell all
   six founders apart. Set the strength to about 60% of the strongest coherent level, so
   founders are distinct but have room to change.
4. Fallback, only if a founder cannot reach that bar from written targets: observe the same
   species under a system prompt containing the seed, offline, and use its own replies and
   activations as the targets, as the persona method in the Neuron Explorer does. Report
   which founders needed it.

After seeding, discard the seed text. It may appear in logs and the UI as a label for the
founder's origin and nowhere else. Keep an option for founders that start with no bias at
all, for experiments.

## 5. Offspring: a genetic algorithm over personas

The paper "n-Queens Solver using GA + WoC" is the inspiration, not the spec. Keep its
ingredients (a chromosome with fitness and age, selection of the fitter, crossover,
mutation, a Wisdom of Crowds consensus, guarding against premature convergence) and choose
the operators that suit this problem.

Chromosome. A villager's persona written in the shared space: for each of about four depth
bands, how its bias lines up with every anchor. Group those numbers by theme, so a gene is
one (depth band, theme) block, for example "how its weights shift it in conflict
situations". The chromosome is recomputed from the villager's current bias, so what it
became in life is what it passes on.

Fitness, from 0 to 1, recomputed every village day: how well the villager met its needs, how
others feel about it, and its language health. A villager whose language is broken scores 0.

Selection. The fitter villagers are eligible. A pair forms when two eligible villagers with
high mutual affinity both choose the `propose_family` tool. Limit births to one every few
village days.

Crossover. For each gene, the child takes parent A's block, parent B's block, or a blend
with a random dominance, with neighbouring depth bands of a theme tending to travel
together. Each parent must supply at least a third of the genome.

Mutation. Small noise on a few genes, or a gene copied from the village consensus.

Wisdom of Crowds. The consensus chromosome is the average of the fittest half of the
village. It is the village's culture: show it, log it, use it as a mutation source, and
optionally let it pull villagers slightly during social contact. Make it switchable so runs
with and without it can be compared, as in the paper.

Premature convergence. If chromosomes become too similar, raise the mutation rate for the
next birth.

Birth, in this order:

1. Record both parents' chromosomes and their free-running replies to about 30 neutral probe
   prompts, some of them village situations in world-card form. These replies are the
   parents' personas as they actually act.
2. Choose the child's species: usually the retiring parent's (no reload), sometimes the
   other parent's or an unloaded one from the list. If a new species must be loaded, finish
   step 1, archive and unload the retiring parent, then load.
3. Nature: cross and mutate the chromosomes, decode the result into the child's species,
   and realize it as many small neuron pushes with the total push matched to the parents'.
   When the child shares a species with a parent, also try a direct neuron-level cross with
   that parent as a second candidate.
4. Nurture, which is also the guarantee: the family resemblance test. The child answers the
   probe prompts. Blind, the orchestrator is shown a child reply next to unlabeled samples
   from parent A, parent B and the plain child species, and says which it most resembles.
   Both parents must each be picked at least a quarter of the time, the plain species at
   most 40%, and the language check must pass.
5. If a parent is under-represented, apply imitation by contrast (4b) toward that parent's
   replies and test again. Give gestation up to about 10 minutes of GPU time, spread between
   villagers' turns over a village day so the village keeps moving.
6. If the test still fails, the pregnancy fails and is logged. Never deliver a child that
   resembles only one parent or neither.

Retiring: retire the parent with the lower fitness (older on a tie). Archive its
chromosome, bias, memories and lineage. The child starts with no memories except who its
parents are.

## 6. How experience changes neurons

After every interaction (a conversation ending, a gift, being refused or ignored):

1. The orchestrator reads the transcript and returns schema-constrained JSON for each
   participant: valence (-1 to 1), intensity (0 to 1), an affinity change toward the other
   villager, and a one-line factual memory.
2. Reinforcement. Compare the villager's activations during this interaction with its own
   running baseline. That difference is the state it was in. After a good experience, push a
   small step toward that state; after a bad one, a small step away. Choose the neurons as in
   4b: consistent across its turns and writing along the direction.
3. Influence. Run the other villager's lines through this villager as if it had said them
   (4b). After a good experience, take a small step toward the other's manner; after a bad
   one, a small step away. Scale by affinity.
4. No decay: changes are permanent, but the total push is bounded.
5. Language check: two fixed neutral prompts, short free-running replies, the loop check
   and the orchestrator's coherence score. If unhealthy, roll back the update. To keep turns
   fast, run the full check when accumulated change passes a threshold and always during
   sleep, when tiny doses are pruned and the budget is renormalized.

Log every change with its cause: who, what was said, which neurons, how much.

Personality readout, for display only: now and then the orchestrator rates each villager's
recent replies on a few plain scales (warm to cold, cheerful to gloomy, bold to timid, and
so on). This is measured from behavior and is never shown to the villager.

## 7. The world

- A tile map of about 30x20 tiles at 16 px: homes with beds, a kitchen and garden, a well, a
  plaza with benches, a playground, a pond. Food must be gathered or cooked, so villagers
  have reasons to cooperate and share.
- Needs from 0 to 100 that decay over time: hunger, energy, social, fun, hygiene. A day and
  night cycle; sleep happens at home.
- Tools, exposed through each model's native tool-calling format with a tolerant parser:
  `move_to`, `look`, `eat`, `gather`, `cook`, `sleep`, `wash`, `play`, `talk`, `give`,
  `propose_family`, `wait`. Each returns a short factual result.
- Turn scheduler: villagers act one at a time in rotation. A conversation is a bounded
  exchange between two villagers in the same place.
- Malformed tool call: retry twice, then fall back to `wait`.

## 8. Memory and loop prevention

- Short-term: the last several events and turns.
- Long-term, in SQLite: one factual line per event with time, place, who, valence and
  importance. Retrieve the top few by recency, importance and relevance for each turn.
- Relationships: per other villager, affinity, familiarity, last meeting and how it went.
- Sleep writes a short factual summary of the day and prunes low-importance memories.
- Memories are written by the orchestrator in neutral language. They record what happened
  and how it went, never what the villager is like.
- Loop prevention: block a tool-and-argument pair after three repeats in a row, cap
  conversation length, add a cooldown before the same pair talks again, show "time since
  last" for each need, and run the loop check on every reply.

## 9. Graphics

- Browser front end served by the Python backend, no build step, canvas with integer
  nearest-neighbour scaling that fits any window.
- Cute 16-bit style sprites, original designs only (do not imitate existing game
  characters), generated in code: body shape from the species, palette and features derived
  from the chromosome, so a child visibly resembles its parents. Four directions, two-frame
  walk, idle bob, and emotes (heart, zzz, exclamation, music note). Speech bubbles.
- Panels: a selected villager's needs, its chromosome as a heat strip (themes by depth
  band), the personality readout, relationships and memories; a change log ("after talking
  with X: stepped toward X's manner; neurons ..."); the lineage tree with each child's
  resemblance to both parents; the village consensus; pause, step, speed, save, load.
- Debug view: the exact prompt and raw output of any turn, and any orchestrator verdict.
- Added with the brief: the Neuron Explorer's visualizer, adapted to the pixel style, so
  clicking a villager shows its internal neurons.

## 10. Experiments

- A headless mode with seeds and full event logs, no rendering.
- Translation: for each species pair, held-out quality, and a behavior test: translate one
  founder's persona bias into another species and have the judge say blind whether the
  second model now shows the same persona.
- Inheritance: across many births, including cross-species ones, how often the blind judge
  picks each parent, compared with unrelated villagers as a control. Run it three ways:
  nature only (step 3), nurture only (step 5 from a blank child), and both. This shows what
  each channel contributes.
- GA alone versus GA plus Wisdom of Crowds, same seeds: mean village fitness per
  generation, chromosome diversity, number of rollbacks.
- Rule check: with all biases removed, villagers of one species should be indistinguishable.

## 11. Phases

0. Bring-up: load all eight species and the orchestrator, adapters, VRAM, tool-call smoke
   tests. Choose the starting six.
1. Steering core: read and push neurons on every supported species; the bias store.
2. Shared space: anchor corpus, per-species activations, translation, quality report.
3. Imitation by contrast, founder seeding for all six, and the family resemblance test,
   proven outside the village: breed two founders within a species and across species.
4. Headless world: needs, tools, scheduler, memory.
5. Experience changes neurons: orchestrator verdicts, reinforcement, influence, rollback.
6. Genetics in the village: fitness, pairing, gestation, birth, retirement, species swap.
7. Graphics and panels.
8. Experiments and a README.

Phase 3 is the riskiest. If cross-species children cannot pass the resemblance test, stop
there and report what was measured before building the world on top.

## Constraints

- Python with `uv`, FastAPI, transformers, bitsandbytes, SQLite. Keep dependencies few and
  modules small: `models/`, `steering/`, `shared_space/`, `genetics/`, `world/`, `memory/`,
  `web/`.
- Everything is saved and resumable: world, chromosomes, biases, memories, lineage.
- Keep the style of the existing project: comments that record what was measured and why.

## Report back after each phase

What works, what was measured (VRAM, seconds per turn, translation quality per species
pair, resemblance rates), what changed from this plan and why, and anything that did not
work. Say plainly when a species or mechanism fails.
