# Progress

One section per phase of `SPEC.md` section 11: what works, what was measured, what deviates from the
plan and why, what did not work. Raw numbers are in `bench/bringup/*.json`, `bench/tool_choice/*.json`
and `bench/history.jsonl`.

| phase | state |
|---|---|
| 0 Bring-up | done (2026-12-08); revised the same day: memory layout changed, roster rebuilt from 52 measured models |
| 1 Steering core | done (2026-12-08) |
| 2 Shared space | done (2026-12-08) |
| 3 Imitation, founders, resemblance test | done twice (2026-12-09): in chat, then in the village's own setting after phase 4 showed chat-made founders do not work there. Five of six founders show their seed; four of six test children are delivered, all those born into a parent's species |
| 4 Headless world | done (2026-12-09) |
| 5 Experience changes neurons | done (2026-12-09) |
| 6 Genetics in the village | done (2026-12-09): two births in the running village, one into a species new to it |
| 7 Graphics and panels (plus the pixel-style neuron viewer) | done (2026-12-09) |
| 8 Experiments and README | done (2026-12-09), except the GA with and without the consensus in the village (run on the operators only) |

## In short

What works, with the number that says so (details in the phase sections):

- **Six species and an orchestrator stay loaded**, one generation at a time; a turn takes about a second.
- **Personality as neurons.** Five of the six founders show their seed in what they say through `talk` in
  the village (judged 3.8 to 6.5 of 10, the plain species 0 to 1.2) while 96 to 100% of their tool calls stay
  valid. Blind, a line is matched to its founder's seed 67% of the time (chance 17%). The sixth (Pip, the
  prankster on WePocket) does not take.
- **Rule 1 holds where it can be checked**: no word describing a manner in the card, the tools, or anything a
  chat template adds, on every one of 772 prompts of a village day; two bias-free villagers of one species
  are told apart 49% of the time (chance 50%).
- **A persona crosses species by its chromosome**: recognised in 56% of lines on average over thirty
  translations (chance 33%), 63 to 100% for the two strongest founders.
- **Children take after both parents**: four of six births pass the blind resemblance test, all of those
  born into a parent's species, across architectures included; two more were born in the running village, one
  into a species loaded for it. In a five-way line-up the parents get 46% of the picks, two unrelated
  villagers 16%.
- **Experience changes neurons in the right direction**: after twenty-odd good interactions a villager's
  lines are judged closer to its partner's (3.18 to 4.21), after bad ones not; a change that breaks language
  is rolled back exactly.
- **The page**: the village, the panels, the debug view, and the Neuron Explorer's map in pixel form.

What does not, said plainly:

- **A manner costs some of what a villager does.** The stronger the persona, the fewer fitting actions; three
  founders let their hunger run to zero in a day. Founders sit where both still hold, which for three of them
  is a mild manner (judged about 4).
- **Founders made the way the brief describes (in chat) do not work in the village**; phase 3 was redone in
  the village's own setting.
- **Granite does not take a child's persona** as a third species; nurture alone rarely makes a child in ten
  minutes; imitation on top of nature never turned a failing child into a passing one.
- **Nobody proposes**: both village births were between pairs the village arranged.
- **The GA with and without the consensus was not run in the village** (operators only).
- Everything here is one run per measurement on one machine.

## Phase 0: bring-up

Machine: RTX 5090 (32,607 MiB = 31.8 GiB; all "GB" below are GiB), 64 GB system RAM, Windows 11,
torch 2.14.1+cu130, transformers 5.27.0, bitsandbytes 0.50.2, llama.cpp build b13082 (CUDA 13.5).
Orchestrator: `google/gemma-4-12B-it-qat-q4_0-gguf` through llama-server.

### The bar a species has to clear

Measured with the neutral draft world card, no biases, temperature 0.6 / top_p 0.95:

| | test | limit |
|---|---|---|
| loads | 4-bit NF4 from a class that ships with transformers (no code executed from the model repo), ungated, 8k context, MLP sites hookable, push check | must hold |
| calls | `scripts/phase0_bringup.py`: two card states x 8 samples | at least 15 of 16 calls parse |
| chooses | `scripts/tool_choice.py`: five states with an obviously fitting action (hungry with vegetables in the kitchen, greeted, exhausted at home at night, asked for food while carrying meals, filthy at the well) x 8 samples | at least 38 of 40 valid, at least 27 of 40 fitting |
| converses | `scripts/conversation.py`: 9 conversations of up to 4 exchanges with a partner of another family, every turn a full tool-calling turn; the orchestrator scores each line 0-9 for answering what was just said (read as an expected value from its token probabilities, the Explorer's judge) | responsiveness at least 5.0, at most 20% of lines repeating itself or echoing the partner |

Where the limits come from: 27/40 is where the two Qwen3.5 tunes of the original list sit. The conversation
limits are set in the gap the measurements left: every model that holds a conversation scored 5.3-9.0 with
0-14% repeated lines, every model that loops scored 1.5-4.8 with 36-83%. Nothing landed in between.
Two passers are not at 40/40 valid calls (S5-nano 39, ContextPilot 38); a malformed call is retried in the
village, so 95% was accepted.

### The roster: ten species that pass

| key | repo | architecture | GPU resident + active | sites x neurons | tok/s | s per turn | fitting /40 | responsive /9 | repeated lines |
|---|---|---|---|---|---|---|---|---|---|
| gemma | google/gemma-4-E4B-it | Gemma 4 | 2.13 + 1.25 GB (+5.6 GB RAM) | 42 x 10240 | 12 | 2.6 | 37 | 5.3 | 3/32 |
| ministral | mistralai/Ministral-3-3B-Instruct-2512-BF16 | Ministral 3 | 1.63 + 0.75 GB | 26 x 9216 | 30 | 0.9 | 37 | 6.9 | 0/17 |
| s5 | maritaca-ai/S5-nano | Qwen3.5 | 1.94 + 1.18 GB | 32 x 9216 | 12 | 1.7 | 33 | 9.0 | 0/10 |
| bolt | nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 | Gemma 4 | 2.13 + 1.25 GB (+5.6 GB RAM) | 42 x 10240 | 11 | 1.9 | 32 | 6.3 | 1/25 |
| granite41 | ibm-granite/granite-4.1-3b | Granite 4.1 | 1.68 + 0.48 GB | 40 x 8192 | 19 | 1.4 | 32 | 9.0 | 0/12 |
| wepocket | tencent/WePocketModel1.0-4B | Qwen3.5 | 1.94 + 1.18 GB | 32 x 9216 | 15 | 2.3 | 32 | 8.1 | 0/12 |
| qwen-agent | khazarai/Qwen3.5-4B-Agentic-Coding | Qwen3.5 | 1.94 + 1.18 GB | 32 x 9216 | 15 | 2.5 | 29 | 8.6 | 0/10 |
| qwen35 | Qwen/Qwen3.5-4B | Qwen3.5 | 1.94 + 1.18 GB | 32 x 9216 | 14 | 2.6 | 29 | 8.3 | 0/13 |
| neohorse | TokenRhythm/NeoHorse-1-4B | Qwen3.5 | 1.94 + 1.18 GB | 32 x 9216 | 14 | 2.6 | 27 | 9.0 | 0/17 |
| qwen-dist | empero-ai/Qwen3.8-4B-Distill | Qwen3.5 | 1.94 + 1.18 GB | 32 x 9216 | 15 | 2.1 | 27 | 8.5 | 0/17 |

An eleventh passes and is kept as an alternate in `candidates.json`: tencent/ContextPilot-E4B (Gemma 4;
33/40 fitting, 38/40 valid, 5.4, 5/35).

Push check for all ten: input-side push equals output-side push to 0.7-5.6% of the logit change (bf16
rounding); one unit of dose moves the residual by exactly one unit on every architecture except Gemma 4
(see "Gemma's dose" below).

**S5-nano uses the neutral tool block, not its template's tool section.** That section (the Qwen3.5 one) ends
"You may provide optional reasoning for your function call in natural language BEFORE the function call", and
S5 took the offer on every turn: 94-118 tokens and 7.7 s, with its thinking mode already off. With the neutral
`<tools>` block a turn is 15-21 tokens and 1.7 s, and it was measured again in that form (the row above; with
the template's section it had 37/40 fitting, 6.6, 0/21). The price: it answers a greeting with `talk` 3 times
in 8 instead of 7.

**Starting six: gemma, bolt, ministral, granite41, wepocket, qwen-agent** (`STARTING_SIX` in
`registry.py`): every architecture in the roster. Reserve: s5, qwen35, neohorse, qwen-dist.

### Out of the roster

Four species of the brief's list fail the bar. They stay loadable by key from `candidates.json`.

| key | repo | why |
|---|---|---|
| hermes | NousResearch/Hermes-3-Llama-3.2-3B | 16/40 fitting; repeats 15 of 36 conversation lines |
| phi | microsoft/Phi-4-mini-instruct | 23/40; repeats 14 of 31 lines. (It was itself the replacement for Phi-4-mini-reasoning, which chose a fitting tool 6 times in 40 and only called tools when its reply was opened for it.) |
| granite | ibm-granite/granite-4.0-micro | 29/40, but repeats 25 of 30 lines: it echoes what was said to it. Its successor Granite 4.1 does not. |
| smol | HuggingFaceTB/SmolLM3-3B | 9/40 (it calls `look` 30 times in 40); repeats 7 of 13 lines |

### What the search found (52 models measured)

`bench/candidates.md` has every model with its numbers. In short:

- **Only four architectures produced a passer**: Qwen3.5-4B (the base and five tunes), Gemma 4 E4B (the base
  and two tunes), Ministral 3 3B, Granite 4.1 3B.
- **The roster is therefore not diverse.** Six of ten species are Qwen3.5-4B tunes: same MLP sites, same
  neuron indexing. "Cross-species" between two of them is a much easier case than between two families,
  and phases 2 and 3 have to report the two cases apart.
- **Failed on tool choice** (fitting, of 40): Qwen3-4B-Instruct and its tunes Jan-nano, Jan-v3, and Qwen3-4B
  with thinking off (all 16: they talk when someone is there and call `look` when alone, even after having
  looked), Llama-3.2-3B 19, Qwen2.5-3B 22, Granite 4.2 21 and the hardened 4.1 23, Granite 4.0-H-micro 25,
  Falcon-H1 16, Arcee AFM 10, Kanana-2 3, Ministral-3 Reasoning 13, StandardOne 20, and of the Qwen3.5
  tunes Wald 24, DeepSeek distill 25, Apodex 22, KnowLine 19, Agents-A1 18, AREX 15, OCC (27, but 36/40
  valid), h2o-lightning 4 (garbled output).
- **Failed because they think instead of acting** (0/40 inside the 120-token budget): Nanbeige4.1,
  Nemotron-Labs Dory, Qwen3.5-4B-Neo, smol-tools-4b; Llama-3.1-Nemotron-Nano with thinking switched off
  writes prose instead of calls (0/40 fitting).
- **Failed on conversation after passing tool choice**: Gemma 3 4B (27/40, but 7 of 19 lines repeated),
  Jamba2-3B (27/40, responsiveness 1.6).
- **Gemma 4 tunes that do not work as villagers**: Gemopus 0/40, Gemma4NPC 1/40, basal-omni 16/40.
- **Models whose code runs from their own repo** (read first, loaded only at the pinned commit; both files
  are model definitions with no file, network or process calls):
  - *Spark-X2.6-4B* was written for transformers 4.57. It runs here after four adaptations in the loader
    (tied weights declared as a list, mask builders called with 4.x argument names, an activation cast that
    becomes bytes under 4-bit weights, logits taken from the embedding table) and with its template's
    "you are a helpful assistant." line removed (rule 1). Loaded: 2.0 + 0.6 GB, 36 sites x 10240, exact dose
    unit, 2.3 s per turn. It then **fails the bar**: 37/40 valid (limit 38), 31/40 fitting, responsiveness
    4.6 (limit 5.0), 5 of 25 lines repeated ("I'd like to keep chatting with you a bit longer, Ada." three
    times running). With the neutral tool block instead of its own call format: 13/40 fitting.
  - *Nanbeige4.2-3B* was written for transformers 4.42. It loads with every weight present and then emits
    only `<think>` tokens: 4-bit or unquantized, with or without the KV cache. It cannot run on the library
    version the rest of the roster needs.
- **No Inkling near 4B exists.** The smallest, thinkingmachines/Inkling-2-Mini, has 26.4 B parameters (a
  mixture of experts with about 3.4 B active): roughly 15 GB in 4-bit, five times a villager's share.
- **Not measured**: Nemotron-Mini-4B and Apertus-4B (4,096-token context), Gemma-4-E2B
  (its MLP width changes from layer to layer, which the site code does not handle), the QAT-mobile Gemma
  (weight shapes do not match its config), toffee-3b (no chat template).

### What building the tests taught

- **Same-family pairs echo each other.** With Gemma 4 as the partner, Gemma 4 and its tunes repeated 10-34%
  of their lines; against a Qwen partner the same models repeated 4-14%, and no Qwen-based model repeated a
  line against Gemma. Phi talking to Phi repeated 52%. So the conversation test always uses a partner of
  another family, and the village should expect same-species pairs to loop more (section 8's loop
  prevention will be needed there first).
- **Leaving is usually not a failure.** Most exits follow a closing statement ("I slept well too!") or do
  what was proposed (asked "What do you think about starting a family?", one villager called
  `propose_family`). The bar therefore judges the lines that are said, not whether the villager stays.
- **Openers matter.** "I lost my basket near the garden, have you seen it?" is answered with `look` or
  `move_to garden`: a fitting action, and no measure of conversation. The test uses openers that ask for
  words.
- **A single greeting is not a reliable signal.** Ministral answers "Good morning! Did you sleep well?" with
  `talk` 33 times in 64, `look` 24, and `sleep` 7.
- **The draft card invites `look`.** Several families call it first although the card already states what
  it returns. The phase 4 card should be checked against `tool_choice.py` before the world is built on it.

### Memory: everything stays loaded

Nothing is loaded or unloaded during play. With the starting six and the orchestrator:

| | first measurement (other six) | now |
|---|---|---|
| six villagers at rest | 15.15 GB | 12.57 GB (11.3 GB resident + the active villager's output matrix) |
| orchestrator | 9.21 GB (4 slots x 4096 tokens) | 7.2-7.7 GB (1 slot x 8192 tokens) |
| peak, one villager turn on a full 8k context | +2.0 GB | +0.65 GB |
| free on the card at rest, with 1.8 GB used by other programs | 4.7 GB | about 8.3 GB |
| handing the turn to another villager | - | 26 ms median, 29 ms max |
| system RAM held by lookup tables | - | about 17 GB (two Gemma 4 per-layer tables of 5.6 GB, six output matrices) |

(The last run was taken with 3.7 GB of other programs on the card, a browser and a game launcher; it showed
6.5 GB free. The 8.3 GB figure is the same run with the 1.8 GB baseline of the earlier measurements.)

1. **Output matrices live in pinned RAM.** Every species ties its output matrix (hidden -> vocabulary) to
   its token embedding table, and bitsandbytes leaves it unquantized: 0.5-1.25 GB of bf16 per villager, of
   which only the generating villager's is ever multiplied. Since only one model generates at a time, each
   matrix stays in pinned system RAM (token lookups read it there) and is copied to the GPU when its
   villager becomes the active one. Measured alternatives on Qwen / Gemma / Hermes / SmolLM3: an NF4 head on
   the GPU agrees with the exact head on the top-1 token only 93% / 96% / 93% / 77% of the time; an int8
   head 98% / 99% / 99% / 96% for half the saving; the copy from pinned RAM takes 10-25 ms and changes
   nothing.
2. **The orchestrator runs with one slot in the village.** Parallel slots cost about 0.5 GB each whether
   used or not. A single verdict is as fast as before (0.9 s); a batch of 8 takes 6.4 s instead of 3.9 s.
   Offline benchmarks that do not hold six villagers can still ask for four slots.
3. **A long prompt is read in 2048-token pieces** on the KV cache, so the working memory of a full 8k
   context is that of a 2k one.

### Deviations from the plan, and why

1. **Folder**: the project lives in `C:\Users\502ch\neuron village` (the folder the session was opened in),
   not `neuron-village`. The GitHub repo is `chris01-dev/neuron-village` (private).
2. **The species list changed.** Of the brief's eight, four remain (gemma, ministral, qwen-agent, qwen-dist);
   six measured replacements joined them (sections above). The roster holds ten species instead of eight.
3. **Pushes are applied on the output of the down projection**, as one vector per site, built by passing
   the sparse activation vector through the quantized down projection itself. That is section 4a's bias,
   exact for the 4-bit weights, and it costs the same for 3 or 3,000 pushed neurons. The Explorer's
   input-side pre-hook is kept (`LM.next_logits(inpush=...)`) and the two are checked against each other
   per species. Addendum part A asks for the input-side per-row push to be ported in phase 1; that
   reconciliation is phase 1 work.
4. **Gemma 4 E4B's footprint**: its language model has 7.5 B parameters, of which
   `embed_tokens_per_layer` (262144 x 10752) is 2.8 B = 5.6 GB in bf16, never quantized. The table is only
   indexed by token id, so it is kept in system RAM and only the looked-up rows go to the GPU.
   (accelerate's own CPU offload copies the table to the GPU on every forward pass: 1.7 tok/s and an 8.6 GB
   peak; its hooks also pinned a GPU copy of the vocabulary matrix and are removed.) Each Gemma 4 species
   costs 5.6 GB of RAM this way, and the starting six hold two.
5. **Gemma's dose saturates.** Its MLP output passes an RMSNorm (`post_feedforward_layernorm`) before the
   residual add, and the block output is scaled by `layer_scalar`. A push therefore changes the direction
   of a fixed-norm write instead of adding to the residual: at dose 0.05 the residual moves 1.1-2.5x the
   nominal amount (the small-signal gain varies by token), at dose 0.5 only 0.3-0.8x. The site gain is
   measured per site rather than assumed, but for Gemma a dose is only linear while small. Phase 1 has to
   decide how doses are budgeted on this family; it now concerns two of the starting six.
6. **Granite uses the neutral `<tools>` block** instead of its template's own tool rendering, which adds
   "You are a helpful assistant with access to the following tools ..." (identity text, rule 1). Granite 4.1
   was measured again with the block: 40/40 valid, 32/40 fitting, responsiveness 9.0.
7. **The world card goes in the system role.** With no system message, Ministral (and Granite, SmolLM3,
   Nanbeige, Arcee among those measured) insert a vendor system prompt ("You are Ministral ... Le Chat").
   Supplying the card as the system message replaces it. Qwen prints format reminders for tool calls, which
   do not describe the model. The phase 4 rule test will check the fully rendered prompt of every species.
8. **Orchestrator**: Gemma 4's template thinks by default and `--reasoning-budget 0` did not stop it; each
   request now sends `enable_thinking: false`, after which the first token's log-probabilities are the
   score digit's. `Orchestrator.score()` is the Explorer's expected-value judge re-created on that.
   JSON-schema output always parses, but numeric `minimum`/`maximum` are not enforced by the grammar
   (intensity came back as 3 on a 0..1 field), so numbers must be clamped by the caller.
9. **transformers**: `use_kernels=False` on every load (5.27 otherwise fetches a hub kernel for Qwen's
   linear attention that fails to import on Windows). Qwen's linear-attention layers therefore run the
   reference implementation, which is why the Qwen-based species run at 15 tok/s.
10. **llama.cpp**: every recent build is tagged pre-release; b13082 is the build used.
11. **Code from a model repo** can be loaded (`Family.remote_code`), but only at a commit recorded with the
    species (`Species.revision`), after that code has been read; a test checks that every such species is
    pinned. No species in the roster needs it.

### Not working / open

- **Diversity** (above): four architectures in ten species. The two candidates for a fifth family that
  needed their own code executed were tried and did not make it (Spark fails the bar, Nanbeige 4.2 does not
  run on this library version).
- **Each conversation number is one run of 9 conversations.** Two passers sit near the limit (Gemma 4 at 5.3,
  ContextPilot at 5.4 with 14% repeats); their margin is smaller than the run-to-run spread is likely to be.
- **Gemma's dose** (deviation 5).
- **Disk**: the measured models take about 460 GB of the Hugging Face cache: 95 GB for the ten in the
  roster, about 365 GB for the rest, which can be deleted.

## Phase 1: steering core

`scripts/phase1_steering.py <key>` runs everything below on one species; all ten roster species were run
(`bench/steering/<key>.json`). New code: `village/steering/` (health, judge, scale, bias, trials) and the
read/push additions in `village/models/lm.py`.

### What works, with the numbers

| | Ministral 3 | Granite 4.1 | Qwen3.5 (six species) | Gemma 4 (gemma, bolt) |
|---|---|---|---|---|
| input-side push against output-side push, per batch row (difference in reply log-probability / size of the effect) | 0.019 / 8.3 nats | 0.105 / 27.4 | 0.005-0.007 / 0.5-2.7 | 0.009-0.020 / 1.2-1.3 |
| a row without a push, in a batch whose other rows are pushed | unchanged (0.0) | 0.0 | 0.0 | 0.0 |
| a push of nominal size d at a site moves the residual by (16 neurons, five depths; x nominal) | 1.00 at every d | 1.00 | 1.00 | 0.05: 0.98-1.26; 0.2: 0.83-0.99; 0.35: 0.63-0.94; 0.5: 0.49-0.87; 1.0: 0.27-0.66 |
| a neuron's natural range as a dose (median by depth quarter) | 0.049, 0.037, 0.036, 0.037 | 0.037, 0.027, 0.021, 0.030 | about 0.036, 0.029, 0.030, 0.025 | 0.024, 0.020, 0.014, 0.008 |
| stored bias against the same pushes given per row (max logit difference) | 0.0 | 0.0 | 0.0 | 0.0 |
| untouched replies judged healthy | 3/3 | 3/3 | 3/3 each | 3/3 each |
| deliberately broken model (4 neurons at dose 2.5) caught by the health rule | 3/3 | 3/3 | 3/3 each | 3/3 and 2/3 |

- **The two push paths are the same push.** Reply log-probabilities agree to 0.2-1.7% of the effect. Greedy
  rollouts under the two are usually token-identical, but not always (4 of 30 rows diverged after a flipped
  token): the Explorer's finding that a greedy text is sensitive to rounding holds here too. The village
  keeps the output side (one vector per site, the same cost for 3 or 3,000 neurons); the input side is there
  for checks and for the neuron viewer.
- **The bias store** holds `{(site, neuron): dose}`, saves atomically, appends every change with its cause
  to a log, prunes small doses and bounds the push per site and in total. A 240-neuron bias saved, loaded
  and applied gives exactly the logits of the same pushes passed per row, and removing it restores the
  model.
- **The judge** is the Explorer's (same prompts, expected value over the score digit), read from the first
  answer token's probabilities in llama.cpp. On untouched replies it gives 6.2-10 for coherence; on the
  replies the oversized push broke, 0-4 (on Bolt one of the three replies survived the push, coherent, which
  is the saturation again).
- **Trials and the tuner** work end to end. As a stand-in for a found recipe, 22-38 neurons whose write
  direction raises "excited" tokens were pushed at dose 0.15 each and the scale tuned by the judge
  (judged style of pushed / untouched / reversed replies on Ministral: 10 / 0 / 0). It passed (mean lift at
  least 3, every reply healthy) on Ministral (lifts 10, 9.8, 9.2 at x1.0), S5, WePocket, qwen-agent and
  NeoHorse; it did not on qwen35 (one prompt at 0.6), qwen-dist (lost its effect at x0.57), Granite 4.1
  (lift 10 but emoji loops at most scales) and both Gemmas ("great great great ..." at every scale tried).
  That recipe is crude on purpose; finding real ones is phase 3. A repeated measurement is served from the
  cache without generating.

### Gemma's dose (the open item from phase 0)

Two things were wrong, and they are separate:

1. *The small-push gain was off.* The gain through the post-MLP norm was a median over tokens of the
   reference text; a nominal push of 0.05 moved the residual 1.08-2.46 times that. Each such site is now
   calibrated at load with one probe push (all 42 sites in one batch, one site pushed per row). After it:
   0.98-1.03 at four of five depths, 1.26 at the last one measured.
2. *Large pushes saturate, and that cannot be calibrated away.* The norm fixes the length of the MLP's
   write, so a push bends it instead of adding to it. What saturates is the total push at a site (one neuron
   and sixteen behave alike). The bias store therefore caps a normed site at 0.25 of the residual norm
   (`SITE_NORMED`), where the response is still 0.8-1.0 of nominal, against 0.6 elsewhere; more than that
   has to be spread over other sites.

A third fact matters for phase 3: Gemma's neurons have a natural range two to four times smaller in dose
units than the other families', so a recipe sized for Qwen is far too strong on Gemma.

### Against addendum part A

| asked for | where it is | differs how |
|---|---|---|
| pre-hook on the down projection's input, reads and adds per batch row | `LM._pre`, `LM._rows_in`, `side="in"` | ported; the village's own pushes go through the output side instead (measured equal) |
| dose unit | `LM._measure_sites`, `LM.unit` | the same definition; the path from the MLP output to the residual is measured per family, and calibrated where a norm follows |
| batched generation with left padding | `LM.generate` | any number of rows with per-row pushes and limits, greedy or sampled; not the three-row streaming form of `steer_multi` (no UI yet) |
| `all_activations`, `full_activations`, `next_logprobs` | `LM`, same names | ported |
| natural range | `village/steering/scale.py` | per species, cached outside git |
| judge, `_ev`, the two prompts | `village/steering/judge.py`, `Orchestrator.score` | the prompts end "Answer with one digit only." because llama-server's chat endpoint gives the first answer token, not a token after a forced prefix |
| `_d4`, health rule | `village/steering/health.py` | unchanged |
| `_batch_logp` | `LM.forced(pushes=..., side=...)` | one pass for any rows, each with its own pushes |
| `_trial`, `_measure`, `_value`, `_tune` | `village/steering/trials.py` | ported, with the fixed-shape batches of the persona method; the "never do X" violation check of `_measure` is not ported (no wish in the village carries such a rule) |
| history file | `bench/history.jsonl` | every benchmark script appends to it |

### Not working / open

- The tuner stops at x0.51 going down; on Gemma that was not low enough for the stand-in recipe.
- `PER_SITE` (0.6) and `TOTAL` (6.0) are placeholders: nothing in this phase measures where a real
  personality breaks.
- Gradient attribution (addendum part B) is not exercised yet: the autograd path through the 4-bit models
  exists in the hook and is phase 3 work.
- The site of Gemma nearest the output still reads 1.26 at a small push after calibration (the probe text
  and the test text differ); the last few sites are outside the band phase 3 will use.

## Phase 2: shared space

Code: `village/shared_space/` (`themes.py`, `anchors.jsonl`, `space.py`), `scripts/build_anchors.py`,
`scripts/phase2_shared_space.py`. Results: `bench/shared_space/report.md` (every pair), `quality.json`,
`site_maps.json`.

### What was built

- **Anchor corpus**: 3,000 short lines of speech, 125 in each of 24 themes (greeting, comfort, conflict,
  humour, food, refusal ...). 1,941 are single utterances from allenai/soda (CC BY 4.0), sorted into themes by
  the orchestrator; 1,059 were written by the orchestrator to fill the themes SODA is thin on (teasing 94,
  humour 63, play 58), each batch in a different voice.
- **Every species reads every anchor** as its own turn after one fixed neutral line, with no personality
  bias; the mean residual per site is kept (float16, 5 GB for ten species, outside git; 15-85 s per species).
- **Coordinates, translation, site matching, chromosome** (`space.py`). Anchors are split 80 / 10 / 10: fit,
  choose (ridge strength, site matching), report.

### What was measured

Directions translated are differences between two held-out anchors' activations; the score is the cosine
with the difference the same two anchors really have in the target species.

| pairs | cosine, site to matched site | a persona-like field through the chromosome |
|---|---|---|
| the same species | 0.96 (0.95 - 0.97) | 0.97 |
| two species of one architecture (30 ordered pairs) | 0.93 (0.87 - 0.97) | 0.97 |
| **two architectures (60 ordered pairs)** | **0.85 (0.81 - 0.88)** | **0.95 (0.93 - 0.96)** |
| chance (the wrong direction) | 0.00 | |

- Across architectures the right direction is the nearest of 300 for at least 99.6% of the held-out
  directions, in every pair. No pair is weak: the weakest are Gemma 4 into Qwen3.5 (0.81), the strongest
  Qwen3.5 into Gemma 4 (0.88).
- Quality is flat across depth: 0.86, 0.86, 0.85, 0.84 for the four bands.
- "A persona-like field through the chromosome": at every site, the mean of the held-out *excitement*
  anchors minus the mean of the *tiredness* ones; encoded as a chromosome in the source (four depth bands),
  expressed in the target, compared with the target's own field for the same two themes. This is the path a
  parent's persona takes into a child of another species, without any model in the loop.

### Changed from the plan

1. **The coordinates are "mix", not the brief's "profile".** The brief describes a direction by how it
   lines up with each anchor (p = A v) and decodes by solving for the direction with the same profile. That
   is exact only when two spaces are rotations of each other. Its dual describes a direction as a weighted
   mix of anchor activations (c = (A A^T + l)^-1 A v) and decodes by mixing the target's activations of the
   same anchors (u = A'^T c): ridge regression from one space to the other. Both are implemented and were
   measured on every pair:

   | pairs | mix | profile |
   |---|---|---|
   | the same species | 0.96 | 0.93 |
   | one architecture | 0.93 | 0.83 |
   | two architectures | 0.85 | 0.59 |

   A chromosome is still one number per anchor per depth band, grouped by theme; the number now says how
   much of that anchor is in the direction rather than how much the direction lines up with it.
2. **The ridge strength is chosen across architectures, not at home.** Chosen by how well a species brings
   its own directions back, the weakest ridge always wins (0.994 at home) and translation across
   architectures is then 0.74; chosen on twelve cross-architecture pairs it is a hundred times stronger and
   translation is 0.85 (0.003: 0.71, 0.03: 0.80, 0.1: 0.83, 0.3: 0.84, 1.0: 0.83 on the choosing anchors).
3. **Themes are assigned, not clustered.** The 24 themes are named in advance and the orchestrator sorts
   lines into them, so a gene has a name a person can read ("conflict, depth band 3").

### Not working / open

- This phase measures directions, not behaviour: that a translated direction *steers* the target species
  the same way is phase 3's question (and the behaviour test of section 10).
- Site matching collapses onto a few target sites (Ministral's sites 11-16 all match Gemma's site 22). It
  does not hurt the scores; the chromosome averages over depth bands anyway.
- The persona-field test uses two themes whose other anchors helped fit the map. It shows the chromosome
  path works for a theme-shaped direction; a real persona is phase 3.

## Phase 3: imitation by contrast, founders, the family resemblance test

Code: `village/steering/imitate.py` (the method), `frame.py`, `trials.py`, `village/world/spoken.py`,
`village/genetics/founders.py`, `probes.py`, `chromosome.py`, `birth.py`; `scripts/phase3_founders.py`,
`phase3_breed.py`, `phase3_toolcheck.py`, `phase3_tradeoff.py`, `phase3_spoken_check.py`.

**This phase was done twice.** First in plain chat, as the brief describes (a question, a free reply): six
founders accepted, five of six test children passing. Then phase 4 put those founders into the village and
they did not work there (3b below), so personas, probes and the resemblance test were moved to the village's
own setting and everything was made again (3c). The first attempt is kept under `bench/founders_chat`,
`bench/breeding_chat`, `data/founders_chat`: its numbers are what 3a reports, and several of its findings
carry over.

### 3a. The first attempt, in chat

#### Imitation by contrast

The Explorer's persona method (`explorer/brain_persona.py`), ported with text targets, as addendum part B
lays it out: observe own and target replies through the learner; per neuron the paired activation difference,
its t statistic, the cosine with the direction and the carry; three rankings (carry, |cos|, gradient
attribution); a grid of recipes (8/16/24/32 neurons, four push targets, doses proportional to |cos|, capped at
0.35, at most 6 per site); three tiers (paper score, rollouts, judge); tune one scale; prune.

- **Attribution is worth having**: predicted against measured change of the paper score over 100 single
  pushes at dose 0.1 correlates at 0.88 to 0.95 in rank on every species tried, so it was never dropped. The
  gradient is taken at the down projection's output offset and carried to neurons by the chain rule.
- **A persona may take more than one step.** On Bolt and WePocket one step of 32 neurons stayed "subtle"
  (judged value 0.8 and 2.7) and scaling its doses broke language before the manner showed. A second and third
  step, each again at most 32 neurons found against the learner as steered so far, got Mim from 3.35 to 4.83.
  `Options.max_total = 96`.
- **The coherence judge has to be told replies may stop mid-sentence** (they are cut at 64 tokens). Before
  that it called truncated replies broken and the strength curve was not monotonic.
- The run is also a generator (`Imitation.steps()`), so a gestation can be spread between villagers' turns.

#### Founders

| founder | species | seed | judged style (untouched) | neurons | push | share of strongest coherent | fallback | seconds |
|---|---|---|---|---|---|---|---|---|
| Suni | gemma | sunny, chatty optimist | 4.52 (2.21) | 32 | 2.66 | 0.6 | no | 206 |
| Mim | bolt | shy, gentle worrier | 4.83 (0.04) | 48 | 3.25 | 1.0 | no | 297 |
| Gruff | ministral | grumpy, blunt grumbler | 5.56 (0.00) | 32 | 2.14 | 0.8 | no | 103 |
| Tink | granite41 | curious tinkerer | 5.32 (0.03) | 32 | 1.29 | 1.0 | no | 153 |
| Pip | wepocket | playful prankster | 5.16 (0.00) | 56 | 3.42 | 1.0 | **yes** | 516 |
| Lull | qwen-agent | calm, dreamy daydreamer | 8.37 (0.57) | 24 | 1.69 | 0.6 | no | 125 |

All six are accepted (judged style at least 4.0 on five prompts with no prompt describing anything, language
healthy). Push is summed over sites in units of each site's median residual norm.

- **Strength.** The brief asks for about 60% of the strongest coherent level. Only Suni and Lull show their
  seed at 60%; the response is steep near the breaking point (Gruff: style 6.7 at the strongest coherent scale,
  0.6 at 60% of it, 2.1 at 70%, 5.6 at 80%; Mim: 0.0, 0.3, 0.9, 1.6, 4.8 from 60% to 100%). So the rule became: the smallest share from 60% up at which the judge sees the seed
  clearly. Four founders sit at 80 to 100% and so have less room to move than the brief intended.
- **Fallback.** Pip needed it: written targets reached 1.6, the species observed under a system prompt
  reached 5.2. (The system prompt exists offline only, to produce targets; the founder never sees it.)
- **Runs differ.** Written targets are sampled, and the same founder came out between 1.6 and 4.8 across
  attempts. The script keeps the best attempt and never overwrites a better founder with a worse one.
- **Told apart, blind.** Matched to its own seed among the six: 48% of single replies (chance 17%), with Lull
  100% and Gruff 73% but Mim and Tink confused with each other (Mim's worrying comes out as a stream of anxious
  questions, which the judge reads as "answers with more questions"; Tink's curiosity comes out mostly as
  sentences ending in question marks). Told apart as speakers, without the seeds (samples of all six, whose
  reply is this?): 87%, every founder at 77% or more. So the six are distinct from one another, and four of
  them match their seed only loosely. Said plainly: Tink's persona is shallow.

#### The family resemblance test

Thirty probes (twenty chat questions, ten village situations in world-card form, none ever used for tuning a
founder). For each, the orchestrator sees the child's reply next to unlabeled samples of parent A, parent B and
the plain child species and picks one. Pass: each parent at least 25%, plain at most 40%, language healthy.
A blank child scores 0% / 0% / 100% in every run, so the test is not fooled by the plain species.

| parents | child species | kind | A | B | plain | passed | how | seconds |
|---|---|---|---|---|---|---|---|---|
| Gruff (ministral) x Lull (qwen-agent) | granite41 | across architectures, a third species | 57% | 33% | 10% | yes | chromosome, one imitation, weighing | 518 |
| Mim (bolt) x Pip (wepocket) | granite41 | across architectures, a third species | 40% | 37% | 23% | yes | chromosome, weighing | 124 |
| Gruff (ministral) x Lull (qwen-agent) | ministral | across architectures, a parent's species | 50% | 40% | 10% | yes | nature alone (direct cross with A) | 30 |
| Suni (gemma) x Tink (granite41) | gemma | across architectures, a parent's species | 43% | 13% | 43% | **no** | ten minutes used up | 605 |
| Pip (wepocket) x Lull (qwen-agent) | wepocket | one architecture, two species | 43% | 57% | 0% | yes | nature alone | 39 |
| Rook (qwen-agent) x Lull (qwen-agent) | qwen-agent | one species | 43% | 57% | 0% | yes | nature alone (chromosome) | 59 |

Five of six pass, among them three of the four cross-architecture children, so the brief's stop condition is
not met and the work went on. (Rook is a seventh founder made only for the same-species test: the grumpy seed
on Lull's species, style 3.8, not accepted as a founder but a clear enough manner to breed from.)

What was learned on the way:

- **A persona crosses species by its chromosome alone.** One founder's whole chromosome expressed in another
  architecture and realized as neuron pushes, nothing else: the judge picks the founder over the plain species
  in 100% of replies for Lull in Granite and in Ministral, 93% for Gruff in Granite.
- **A manner shows only above some strength.** Each parent gives about half its genes, so each part carries
  about half a persona. At that strength the first child was the plain species to the judge (3% / 10% / 87%).
  So birth keeps what each parent gives as its own part, starts both weighed up to a whole persona between
  them, and lets the test move the weights: a bisection on the balance (the parent picked more often gives
  way), both up while the plain species still shows at the balance, both down when language breaks.
- **Weighing alone is not always enough.** For Gruff x Lull in Granite the balance found by weighing read as
  the plain species (23% / 17% / 60%) and more strength broke language. One imitation of the weaker parent
  (judged value 4.2) and two more weighings gave 57% / 33% / 10%.
- **The language check on two replies is too thin for a newborn.** An early passing child said "I am not a
  cat. I am a cat." on a probe while both check replies were fine. A child must now also have at least 85% of
  its thirty probe replies healthy.
- **The failure.** Tink's manner does not arrive in Gemma: by chromosome 0 to 10%, and two imitation runs made
  it worse (one judged at -2.7 and broke language). Gemma's norm after the MLP caps what a site can carry
  (phase 1), and Tink's persona is the shallowest of the six. The pregnancy fails, as the brief wants.
- Held-out probes: every fifth probe is never imitated. On those six the passing children score in the same
  direction but noisily (for instance 17% / 50% / 33%): six replies are too few to say more.
- The direct neuron-level cross is not always the better candidate: for Rook x Lull (both parents of the
  child's species) halving both parents' doses gave 17% / 83%, and the chromosome candidate was picked.

#### Changed from the plan

- Founder strength: the smallest share from 60% up that shows the seed, not a flat 60% (above).
- A persona in up to three steps of at most 32 neurons (addendum: never more than 32 per step).
- Birth: the parents' parts are weighed by the test before any imitation; a newborn needs healthy probe
  replies, not only the two-reply check; imitation trains on 24 of the 30 probes and the other 6 are reported.
- A second blind check for founders (by voice), reported next to the one against the seeds.
- The control for inheritance is a five-way line-up (both parents, two unrelated villagers, the plain
  species): a three-way choice among two strangers and the plain species makes a child with any manner look
  related to somebody. It is used in phase 8.

#### Not working / open

- Four founders are near their strongest coherent level; Tink is shallow; Mim and Tink are confused by seed.
- Suni x Tink in Gemma fails. Children born into a Gemma-family species from a parent of another species are
  the likely failures in the village.
- Only four architectures are in the roster (six of the ten species are Qwen3.5 tunes), so "across species"
  is reported as across architectures or within one, never pooled.

### 3b. What the village showed about those founders

The first real village turns (phase 4) looked wrong at once: founders answered the world card in character
instead of calling a tool, used up three attempts and fell back to `wait`. Measured per founder at several
scales of its bias, on twelve world-card situations with an obviously fitting action each, five samples each at
the village's sampling settings (`scripts/phase3_toolcheck.py`, `bench/founders_chat/toolcheck_*.json`):

| founder | scale | valid tool calls (of 60) | fitting calls | judged style of what it says through `talk` |
|---|---|---|---|---|
| Suni (gemma) | 0 / 0.45 / 0.75 / 1.0 | 59 / 58 / 42 / 55 | 45 / 48 / 36 / 1 | 1.8 / 2.9 / 1.2 / says nothing |
| Mim (bolt) | 0 / 0.6 / 0.9 / 1.0 | 60 / 60 / 54 / 4 | 30 / 34 / 19 / 1 | 1.1 / 2.4 / says nothing / says nothing |
| Gruff (ministral) | 0 / 0.6 / 0.75 / 1.0 | 60 / 60 / 60 / 58 | 43 / 25 / 24 / 9 | 0.5 / 2.4 / 2.8 / 1.9 |
| Tink (granite41) | 0 / 0.6 / 1.0 | 60 / 59 / 52 | 43 / 38 / 27 | 0.1 / 0.6 / 1.3 |
| Pip (wepocket) | 0 / 0.45 / 0.6 / 1.0 | 60 / 56 / 47 / 3 | 40 / 25 / 7 / 0 | 0.1 / 0.2 / says nothing / says nothing |
| Lull (qwen-agent) | 0 / 0.6 / 0.9 / 1.0 | 60 / 60 / 40 / 33 | 46 / 35 / 5 / 3 | 0.4 / 2.3 / 3.6 (3 lines) / says nothing |

Two failures at once. The stronger the bias, the less the villager acts through tools: at the strength the
founders were accepted at, Mim and Pip produce almost no valid call. And the manner hardly shows in what
the villager says: the judged style of its `talk` lines stays under 3 wherever it still says ten lines or more
(Lull reaches 3.6 on the three lines it still says at 0.9), for founders judged 4.5 to 8.4 in chat. A persona made in chat is a persona for chat. A villager's every reply is a tool call, so that is
where the manner has to be made and judged. The brief's acceptance test for founders (free-running replies,
language check, told apart) cannot see this, and neither could mine.

### 3c. Again, in the village's own setting

**The setting** (`steering/frame.py`, `world/spoken.py`). A prompt is a line another villager has just said;
the model's input is the full world card of that moment with the twelve tools; the reply is already begun as
this species' own `talk` call up to where the text starts, so what is generated is the spoken line. How a
species begins that call is not assumed but read from a call the plain species makes itself: five formats in
six species (`<|tool_call>call:talk{text:<|"|>` on Gemma, `[TOOL_CALLS]talk[ARGS]{"to": "Ada", "text": "` on
Ministral, JSON in `<tool_call>` on Granite, two different XML layouts on the two Qwen tunes). Targets are
written the way the species would have written them inside the call. Imitation, trials and the judge all take
the setting as a parameter; chat is the other one.

**Acting is part of health** (`tool_check`): twelve world-card situations with an obviously fitting action,
from scratch (nothing begun for the villager), at the village's sampling settings. Coherent now means: every
judged line healthy, at least 90% valid calls, and at least three quarters of the plain species' own share of
fitting calls (the plain species fit 50% on Bolt to 94% on Gemma).

**What a manner costs.** In this setting the method finds the manner at once (the first recipes are judged 7
to 8 on the spoken lines) and the same push changes what the villager does: calls stay valid, but a grumbler
made on Ministral chose a fitting action in 21% of the situations instead of 81% (it mostly sleeps or looks
around, whatever the situation). Measured on that founder (`bench/founders/tradeoff_Gruff.json`):

| recipe | scale | judged style of the lines | valid calls | fitting calls |
|---|---|---|---|---|
| plain Ministral | | 0.0 | 100% | 81% |
| all sites, as found | 0.5 / 0.75 / 1.0 | 3.2 / 4.8 / 6.7 | 100% / 100% / 100% | 61% / 56% / 11% |
| all sites, balanced | 0.5 / 0.75 / 1.0 | 2.4 / 2.6 / 4.3 | 100% / 69% / 39% | 75% / 64% / 33% |
| lower half of the depth, balanced | 0.5 / 0.75 / 1.0 | 1.4 / 3.3 / 5.5 | 100% / 100% / 86% | 83% / 89% / 25% |
| upper third, balanced | 0.5 / 0.75 / 1.0 | 0.7 / 1.1 / 3.2 | 89% / 92% / 42% | 64% / 53% / 25% |

Three things were tried to buy the manner cheaper:

- *Balancing* (`Imitation.balance`): one backward pass per situation gives each neuron's effect on the
  likelihood of the villager's own action there; a recipe's doses are projected onto what leaves all twelve
  unchanged to first order. It helps at moderate strength (89% fitting at a judged 3.3, against 56% at 4.8
  unbalanced) and stops helping near x1.0.
- *Depth*: pushes in the upper third break the call's syntax before any manner shows; the lower half is the
  gentlest on acting. Founders are searched in two bands, the lower half and all sites.
- *A continuation that holds the actions in place while the recipe grows* (`Imitation.grow`): it holds them
  perfectly (78 to 86% fitting over eight steps) and the manner goes with them (judged 1.4 at most). For the
  grumbler at least, the manner and what it does differently are partly one direction. Kept as a
  measurement, not used.

So a founder is found on the frontier itself (`Imitation.frontier`, `founders.strength`): per band one
balanced recipe walked up in scale, and at each scale the judge reads five spoken lines and the villager's own
calls are counted. The founder sits at the smallest scale from 60% of the strongest coherent level up at
which the seed is clear (judged 4 or more), or where it shows most. Where one step shows little, a second and
third step of 32 neurons are found against the founder so far and scanned the same way. The three tiers of
the full method are not run for founders: the paper score and the rollouts both favour recipes that the check
on acting then rejects. Accepted from a judged 3.0 ("shows"); "clear" from 4.0.

**The founders.** "From scratch" is the founder with nothing begun for it: sixty calls on the twelve
situations, and the judged style of whatever it then says through `talk`.

| founder | species | seed | judged style of its lines (untouched) | acting: valid / fitting (plain species) | from scratch: lines said of 60 calls, their style | neurons, where, scale | fallback |
|---|---|---|---|---|---|---|---|
| Suni | gemma | sunny, chatty optimist | 3.82 (1.17) | 100% / 92% (86%) | 25, 2.95 | 64, step 3, x2.2 | yes |
| Mim | bolt | shy, gentle worrier | 6.24 (0.33) clear | 100% / 75% (50%) | 30, 6.71 | 56, step 2, x2.2 | no |
| Gruff | ministral | grumpy, blunt grumbler | 6.49 (0.02) clear | 96% / 67% (81%) | 24, 4.78 | 27, all, x0.7 | no |
| Tink | granite41 | curious tinkerer | 4.02 (0.01) clear | 100% / 62% (69%) | 18, 2.24 | 30, all, x1.1 | yes |
| **Pip** | wepocket | playful prankster | 0.44 (0.0) **not accepted** | 100% / 67% (69%) | 21, 0.61 | 53, step 2, x1.7 | yes |
| Lull | qwen-agent | calm, dreamy daydreamer | 3.95 (0.86) | 100% / 67% (78%) | 19, 2.26 | 55, step 2, x0.5 | no |

Five of six show their seed in what they say in the village; two more than one step deep (Mim and Suni, both
Gemma-family, whose sites carry little per dose: Mim's worrier is judged 1.5 at best with one step of 27
neurons at any scale and 6.2 with a second). **Pip fails**: a prankster's lines never appear on WePocket,
from written targets or from the species observed with the seed in its card (which hardly changes what it
says there). Pip enters the village with the faint bias it has. Mim is worth a second look for another reason: the plain Bolt rarely speaks unprompted (it looks
around first: 5 lines in 60 calls) and Mim does (30 of 60).

**Told apart, blind**, on the thirty probe lines (lines another villager says, never tuned on): matched to
its own seed among the six, 67% of single lines (chance 17%; Mim 30 of 30, Tink 26, Gruff 25, Lull 19, Suni
17, Pip 3); told apart as speakers without the seeds, 64% (Mim 30, Gruff 27, Tink 24, Lull 17, Suni 13, Pip
5). In chat the first six were 48% by seed and 87% by voice: chat replies are long and each model's own
habits show in them; a spoken line is a sentence or two.

**The family resemblance test, in the village setting.** The probes are the thirty lines; a child's reply is
the line it says back; a child must also keep at least 85% healthy lines and pass the check on acting
(thirty-six calls before it is delivered). Nurture uses the same frontier as founders. The control is the
five-way line-up: both parents, two villagers who are neither (and were not seeded like either), and the plain
species.

| parents | child species | kind | A | B | plain | delivered | how | line-up: parents / the two unrelated / plain | s |
|---|---|---|---|---|---|---|---|---|---|
| Rook x Lull (both qwen-agent) | qwen-agent | one species | 30% | 47% | 23% | yes | nature alone (direct cross) | 63% / 13% / 23% | 98 |
| Tink (granite41) x Lull (qwen-agent) | qwen-agent | across architectures, a parent's species | 43% | 47% | 10% | yes | nature alone (chromosome) | 63% / 17% / 20% | 97 |
| Gruff (ministral) x Lull (qwen-agent) | ministral | across architectures, a parent's species | 33% | 53% | 13% | yes | direct cross with A, three weighings | 80% / 13% / 7% | 166 |
| Mim (bolt) x Lull (qwen-agent) | bolt | across architectures, a parent's species | 27% | 33% | 40% | yes | direct cross with A, weighings | 50% / 10% / 40% | 134 |
| Gruff (ministral) x Lull (qwen-agent) | granite41 | across architectures, a third species | 20% | 23% | 57% | **no** | two imitations, ten minutes used up | 13% / 27% / 60% | 615 |
| Mim (bolt) x Gruff (ministral) | granite41 | across architectures, a third species | 7% | 13% | 80% | **no** | | 7% / 17% / 77% | 463 |

Four of six are delivered: every child born into a parent's species, across architectures included, and in a
minute and a half to three minutes. The two born into Granite, a third species for both pairs, fail and stay
mostly the plain species. (Rook is a seventh founder made only for the same-species test: the grumbler's seed on Lull's
species, judged 2.3, not accepted as a founder.)

- **What a delivered child sounds like.** Tink x Lull: "The golden hour? When the sun kisses the rooftops?"
  (Tink's questions on Lull's images; from the chromosomes alone, Tink's having crossed from Granite to a Qwen
  tune). Gruff x Lull in Ministral: "I slept. Now I am here, and you are here, and the plaza is full of
  nothing but us." Mim x Lull in Bolt: "I am sorry if I caused you distress. I am here now, and I wish to be a
  good companion."
- **The control.** In the five-way line-up the delivered children's parents get 50 to 80% of the picks between
  them, the two unrelated villagers 10 to 17%; for the two failed children the parents get 7 and 13%.
- **Granite as a third species.** In chat the same cross into Granite passed (3a). Here it does not: a
  persona made in the village setting is held near the limit of what leaves acting intact, a third species
  gets it only through the chromosome, half from each parent, and on Granite imitation on top raises one
  parent at the cost of fitting calls (the test then backs both parts off). It is Granite, not third species
  as such: in the running village a child born into Qwen3.5, which neither parent is, passed from the
  chromosomes alone (phase 6).
- Held-out probes (every fifth, never imitated; six of them): 17 to 50% per parent for the delivered children
  except Mim x Lull, whose six all read as the plain species. Six lines are too few to say more than that
  nothing was only memorized.

Costs measured on the way, all from the world card riding along in every row (1,000 to 1,400 tokens where a
chat prompt has 30): a frontier point takes about 20 s; one backward pass over one row peaks at 17 GB on the
Qwen-family models (3 GB forward), so gradient passes run one row at a time, cached memory is released first,
and the orchestrator runs with two slots during seeding; sixty world-card rows in one batch do not fit. A
killed run leaves its llama-server behind holding 8 to 10 GB; the orchestrator now stops such orphans when it
starts. And the loop check counted any reply under three words as broken, which is right for chat and wrong
for "Yes, please!": spoken lines have their own (`health.d4_line`).

## Phase 4: the headless world

Code: `village/world/state.py` (map, clock, needs, what every tool does), `sim.py` (the turn scheduler and
conversations), `card.py` (the world card), `rules.py` (rule 1 on rendered prompts), `agents.py` (a villager's
mind: a model with its bias, or a scripted stand-in), `spoken.py` (the situations), `village/memory/store.py`;
`scripts/phase4_world.py`; `tests/test_world.py` (19 tests with scripted villagers, no GPU).

### What was built

- **The world.** 30 x 20 tiles: six homes with a bed, a kitchen, a garden, a well, a plaza, a playground, a
  pond. Five needs from 0 to 100 that fall with time (hunger 4, energy 5, social 3, fun 3, hygiene 2 points an
  hour awake). Food has to be gathered (vegetables regrow in the garden, fish in the pond, both scarce for
  six) and is worth more cooked: a vegetable 18, a fish 22, a meal 42, a stew of both 65. Day and night; sleep
  in one's own bed.
- **The twelve tools**, each returning one factual sentence. The parser of phase 0 takes every species'
  format; a malformed call is asked again with the parser's reason, twice, then the villager waits.
- **The scheduler.** Villagers act one at a time in rotation, ten game minutes a round. `talk` opens a
  bounded exchange: the one spoken to answers at once, then the speaker, up to six lines; it ends when someone
  does anything else. Being left without an answer is an interaction of its own ("ignored").
- **Memory** (SQLite): one factual line per event with time, place, who, valence and importance. The card
  shows the last eight events and four retrieved by recency, importance and relevance (who is here, where this
  is). Relationships hold affinity, familiarity, the last meeting and how it went. Sleep stores a summary line
  and forgets what mattered least.
- **The world card**: the rules in the system role (where they replace any vendor prompt), the state in the
  user turn. One template for everyone; only the state fields differ.
- Everything is saved and restored exactly: the same save gives the same future (tested).

### What was measured

**The card on every species** (`phase4_world.py card`; the eight situations of that run, five samples each;
bar 38 valid and 27 fitting of 40):

| species | valid | fitting | rule 1 on the rendered prompt | prompt tokens |
|---|---|---|---|---|
| gemma | 39 | 32 | clean | 980 |
| bolt | 40 | 30 | clean | 980 |
| ministral | 40 | 37 | clean | 1,158 |
| granite41 | 40 | 32 | clean | 1,219 |
| wepocket | 40 | 35 | clean | 1,373 |
| qwen-agent | 40 | 31 | clean | 1,377 |

Rule 1 is checked on the prompt exactly as each model receives it: the card's own text is taken out and what
the chat template and tool rendering added must hold no word describing a manner and no identity line.

**Eight game hours with the six founders** (`phase4_world.py run 8`, no orchestrator, no neuron changes):
265 turns in 5.5 minutes, median 0.85 s a turn (90th percentile 2.1 s), 99.2% of turns a valid call at the
first try, one fallback to `wait`, rule 1 clean on all 268 prompts sent, prompts of 916 to 1,584 tokens. Five
conversations, in voice ("Aye, what's that smell? You've been cookin' again, haven't you?" - "It smells like
a feast, doesn't it?" - "Right. I'll not stand here like a blockhead all day, so I'm off to my bed").
The world refused 37% of the calls (nothing ripe, already there, not tired, a repeat).

### What the first runs changed

- **Founders made in chat do not act** (phase 3b): the reason phase 3 was done again.
- **Nobody answered.** In the first run with working founders all ten remarks were ignored: the one spoken
  to went on with its own plan. The card now says that someone who is spoken to can answer, and the turn in
  which it may do so says who is waiting. Neither says anything about how to answer.
- **A late answer was refused.** The cooldown between two villagers also stopped the one who had been spoken
  to from answering on its own turn. Now only whoever got no answer has to wait before asking again.
- **A villager's whole card became the repeat block's message.** Eight identical lines of it, and the
  villager (Mim, 35 `wait` calls in 41 turns) never left it. The same line is now remembered once, and a
  no-argument tool called three times in a row is not offered at all for the villager's next eight turns.
- **Naps.** A villager could sleep whenever its energy was under 90 and woke ten minutes later. By day it can
  now sleep only when its energy is under 60.

### Not working / open

- **Some founders neglect themselves.** After eight hours Pip and Lull had eaten (hunger 89 and 96) while
  Mim, Gruff and Tink had not (13, 11 and 15): Mim waits or sleeps, Tink looks around (34 of its 51 calls),
  Gruff walks about. The check on acting that founders pass (twelve situations) does not catch a villager
  that drifts through an ordinary day. Fitness will show it.
- A third of all calls are refused by the world; most are small models repeating a call that just failed.

## Phase 5: experience changes neurons

Code: `village/steering/experience.py` (the light size of imitation by contrast: scoring and one small step),
`village/world/experience.py` (verdicts, memories, relationships, the check and rollback, the night's summary,
the personality readout); `scripts/phase5_experience.py`, `scripts/phase6_genetics.py day`;
`tests/test_experience.py`.

### What was built

After every interaction (a conversation ending, a gift, a remark left unanswered, a proposal nobody returned):

1. **The verdict.** The orchestrator reads the transcript and returns, for each of the two, valence, intensity,
   an affinity change and a one-line factual memory, schema-constrained; the numbers are clamped in code. A
   memory that describes the villager instead of what happened ("You are ...", "You always ...") is replaced by
   a plain factual line: rule 1 reaches a villager through its memories too.
2. **Reinforcement.** The villager's turns in the interaction are run through it once more with activations
   captured, and compared with its running baseline (an exponential average of its own speaking turns, used
   after six of them). Neurons whose activation stands at least three standard errors out of their usual
   variation and that write along the residual difference are pushed a small step: toward that state after a
   good experience, away after a bad one.
3. **Influence.** The other villager's lines are run through this villager as if it had said them, as its own
   tool call with the text exchanged, against the lines it really said. A small step toward the other's
   manner after a good experience, away after a bad one, scaled by affinity.
4. A step is at most 16 neurons, 6 per site, doses proportional to |cos|, sized so that an interaction of
   valence 1 and intensity 1 pushes 0.04 in all (a founder's persona is 0.7 to 2.1). No decay; the total
   stays bounded (0.6 per site, 6 in all).
5. **The check, and rollback.** When the accumulated push passes 0.12, and always at sleep: the language
   check of the brief (two neutral prompts, loop check, the judge's coherence) and the check on acting
   (twelve tool calls). A villager that fails goes back to its last healthy bias. At sleep, doses under 0.002
   are pruned first.
6. Every change goes to the villager's bias log with its cause: who, how it went, what was said and heard,
   which neurons, by how much. The page reads its change log from there.

At sleep the orchestrator also writes the day's factual summary into memory, and rates what the villager said
that day on six plain scales (cold-warm, gloomy-cheerful, timid-bold, quiet-talkative, serious-playful,
anxious-calm). That readout is for the page only; nothing of it reaches the villager.

Deviation from the addendum: the light size was to use "activations already captured during the conversation".
They are captured right after it instead, by one teacher-forced pass over the turns (same prompt, same tokens,
same bias, so the same activations): simpler than keeping per-token tensors through the scheduler, and it is
measured below.

### What was measured

**Rollback** (`phase5_experience.py rollback`, Ministral): a harmless change (one neuron per site at dose
0.01) passes the check and is kept; a change large enough to break language (twelve random neurons per site at
0.6; the villager says "port port port port ...") fails it, and the bias is restored exactly.

**Does it move a villager the right way** (`drift`): a plain Ministral villager and Lull alone in a village,
talking again and again, with the verdict fixed by hand (valence +0.8 or -0.8, intensity 0.8) so that only the
neuron mechanism is tested. Before and after, the judge scores how much what the villager says back to the
thirty probe lines sounds like Lull's lines.

| arm | interactions | neuron steps | likeness to Lull, before -> after | coherence | rollbacks | seconds added per interaction |
|---|---|---|---|---|---|---|
| every interaction went well | 9 conversations, 15 unanswered | 22 | 3.18 -> 4.21 | 10 -> 10 | 0 | 2.5 |
| every interaction went badly | 10 conversations, 7 unanswered | 20 | 3.18 -> 3.18 | 10 -> 10 | 1 | 2.7 |
| no neuron changes | 12 conversations, 15 unanswered | 0 | 3.18 -> 3.18 | 10 -> 10 | 0 | 0 |

Good experiences move the villager toward its partner's manner; bad ones do not (their steps point away,
and the judge's scale has little room under 3.2 to show it). One run, twenty-odd interactions: a direction,
not an effect size. The plain villager already scores 3.2 against Lull's lines, which is the floor of this
comparison.

**A village day** (`phase6_genetics.py day`: the six founders, the orchestrator's own verdicts, genetics
listening): 24 game hours in 28 minutes, 707 turns, 92% a valid call at the first try, median 1.2 s a turn.
10 conversations, 2 gifts, 7 unanswered remarks; 38 verdicts with mean valence +0.31 (19 good, 8 bad); 12
neuron steps; 16 checks, no rollback; a median of 1.5 s added per interaction (the largest 12 s, when a check
fell due). Rule 1 clean on all 772 prompts sent. Three of the orchestrator's memory lines described the
villager and were replaced.

- Who changed: Suni (64 to 79 pushed neurons), Mim (56 to 79), Pip (53 to 92). Gruff, Tink and Lull spoke
  too little for their baseline to be ready. The pushes are small beside a founder's: Suni's total moved
  from 0.689 to 0.693.
- Relationships formed as the day went: Suni and Mim +0.5 each way; Suni and Gruff -0.5 and -0.3 after Gruff
  shouted at Suni ("a verbal confrontation", says Gruff's night summary).
- The readout, from behaviour alone: Gruff warm 1.0, cheerful 1.1, bold 9.0, calm 1.5; Suni warm 9.0,
  cheerful 8.1, calm 8.3; Pip warm 8.0, cheerful 8.2 (of 9).

### Not working / open

- **Needs.** By the next morning Mim, Gruff and Tink had hunger at 0, Mim and Lull energy at 0. Pip and Suni
  kept themselves fed. Mim, with `wait` put away, spoke 108 times to a villager who was not there; a tool the
  world refuses three times running is now put away as well.
- Experience is slow to start: a villager needs six speaking turns before its baseline is used, and three of
  the six did not get there in a day.
- The drift test is one pair and one run.

## Phase 6: genetics in the village

Code: `village/genetics/life.py` (fitness, selection, the pregnancy spread between turns, birth, retirement,
the species swap), `chromosome.py` (the operators), `birth.py`, `village/runtime.py` (a village put together,
saved and resumed; `python -m village`); `scripts/phase6_genetics.py`; `tests/test_life.py`,
`tests/test_genetics.py`.

### What was built

- **Fitness**, every village day at midnight: half how well the villager met its needs (the day's mean), 30%
  how the others feel about it (their affinity toward it), 20% its language health; 0 if its last check failed.
- **Selection.** The fitter half is eligible. A pair forms when two eligible villagers with mutual affinity
  have both chosen `propose_family`, no child is on the way and the last birth is far enough back. A proposal
  nobody returns within a day is a refusal, and an experience like any other.
- **The chromosome** is recomputed from each villager's current bias: what it became in life is what it
  passes on. Genes are (depth band, theme) blocks; crossover takes A's block, B's block or a blend, neighbouring
  bands of a theme travelling together, each parent at least a third; mutation is noise on a few genes or a
  gene copied from the consensus.
- **Wisdom of Crowds.** The consensus chromosome is the mean of the fittest half: logged every day, shown on
  the page, a mutation source at birth, and switchable (`--no-woc`).
- **Premature convergence.** When the mean pairwise cosine of the village's chromosomes passes 0.85 the next
  birth mutates three times as many genes.
- **The pregnancy** runs between the villagers' turns, one chunk of GPU work every six turns: record both
  parents (chromosome, push per depth band, what they say back to the thirty probes), choose the species, read
  the plain species, nature, then gestation with the family resemblance test.
- **Birth and retirement.** The parent with the lower fitness retires (the older on a tie): its chromosome,
  bias with the whole change log, memories and relationships go to the run's archive. The child takes its
  home and starts with no memories except who its parents are.
- **The species swap.** The child's species is the retiring parent's (60%), the other parent's (20%) or one
  of the roster that is not in the village (20%, if 7 GB of the card are free). A new species is loaded next to
  the others while the village goes on; a species nobody is left of is unloaded at the birth.
- **Saved and resumed**: world, memories (a consistent copy at every save), biases, baselines, fitness,
  lineage, the archive. A pregnancy interrupted by a save starts over.

### What was measured

In the village of phase 5, continued from its save (`phase6_genetics.py family`):

| | parents | child | species | picked as A / B / plain | acting | how | turns taken meanwhile | gestation |
|---|---|---|---|---|---|---|---|---|
| day 2 | Suni (gemma) x Mim (bolt) | Nib | bolt, the retiring parent's | 33% / 53% / 13% | 97% valid, 83% fitting (plain 61%) | nature alone: direct cross with Mim | 73 | 68 s |
| day 3 | Suni (gemma) x Pip (wepocket) | Faye | qwen35, new to the village | 43% / 30% / 27% | 100% valid, 100% fitting (plain 86%) | nature alone: the chromosomes | 60 | 65 s |

- **Fitness after day 1**: Pip 0.77, Suni 0.74, Mim 0.65, Tink 0.63, Lull 0.62, Gruff 0.55 (needs 0.45 to
  0.82; how others feel 0.25 for Gruff, whom Suni had come to dislike, to 0.75 for Mim). The six chromosomes
  are nearly orthogonal (mean pairwise cosine 0.007): no convergence to guard against yet.
- **The first birth**: Mim retired (the lower fitness of the two) and was archived; Nib took its home. What
  Nib says: "Good morning! I hope you don't mind me being here. How are you doing today?" (Mim's apologies,
  Suni's greeting).
- **The swap**: Qwen3.5 was loaded as a seventh model in 13 s while the village ran (26 GB of the card in
  use); at the birth Suni retired and Gemma, with nobody left of it, was unloaded. Two of the mutated genes
  came from the consensus.
- The village kept moving: 73 and 60 villager turns were taken during the two pregnancies, which took 5.4 and
  3.5 minutes of wall time for about a minute of gestation each.
- Resuming works: both runs started from the previous run's save, the second with a villager born in the first.

### Changed from the plan

- **Nobody proposes.** In a village day and a half no two villagers both chose `propose_family`: small models
  seldom pick a tool no need points to. Both pairs above were arranged by the test script (the two fittest who
  liked each other most), and it says so in its report. The village now has the same fallback as a setting
  (`arrange_after_days`, default 2; 0 turns it off): when nobody has proposed for that long, the two eligible
  villagers with the highest mutual affinity are paired, if they hold any, and the event says it was arranged.
- The retiring parent stays in the village until the birth, and a new species is loaded next to the others
  rather than after unloading the parent: there is room (phase 0), and a failed pregnancy then costs nobody
  their place.

### Not working / open

- Two births, both arranged, both passing by nature alone: the nurture path (weighing and imitation between
  turns) has run outside the village (phase 3c) and not yet inside it.
- Fitness has been computed once. Whether the fitter really are the ones who reproduce, and what the
  consensus does over generations, needs many village days (phase 8 says how far that got).
- Pip was eligible and a parent while showing almost nothing of its seed: fitness rewards keeping oneself fed.

## Phase 7: graphics and panels

Code: `village/web/server.py` (FastAPI around a running village), `looks.py` (what a villager looks like),
`static/index.html`, `style.css`, `village.js` (the map, the panels, the controls), `sprites.js` (sprites
drawn in code), `neurons.js` (the neuron viewer); `python -m village`; `scripts/dev_web.py` (the page with
scripted stand-ins, no GPU).

### What was built

- **The server.** The simulation runs in one background thread, a turn at a time; the browser polls for the
  world's state and the events since its last poll. Pause, play, one step, three speeds, save, and load (back
  to the last save without loading any model again). Nothing the page shows feeds back into a prompt.
- **The village** on a 480 x 320 canvas (30 x 20 tiles of 16 px), scaled by whole numbers with no smoothing to
  fit any window. Scenery is painted in code: grass, paths, a cobbled plaza with benches and the well, the
  kitchen with its stove, fenced garden beds with what is ripe, a playground with a swing and a ball, a pond
  with fish, six homes with a bed each. Night falls and lifts with the clock.
- **Sprites, generated in code** (16 x 20, four directions, two-frame walk, idle bob). Body shape comes from
  the species (ears, build, tail: ten original little creatures, one per species of the roster). Colours and
  features come from the chromosome: its gene table is projected onto eight fixed directions, and each
  projection sets one feature (body hue and lightness, belly, accent hue, eyes, cheeks, marks, size). A child's
  gene table is built from its parents' blocks, so its features fall between theirs.
- **Emotes and speech**: heart, zzz, exclamation mark, music note, and small icons for food, washing and
  gifts, over the villager that just did it; speech bubbles with what was said.
- **Panels.** *Villager*: needs with the time since each was tended, fitness, the personality readout with a
  mark for where it started, the chromosome as a heat strip (themes across, depth bands down; hover for the
  gene), relationships, the change log in plain words ("after talking with Gruff: stepped toward Gruff's
  manner", with the neurons and what was heard), recent events and retrieved memories. *Village*: who is
  expecting and at what stage, the lineage tree with each child's resemblance to both parents, births and
  failed pregnancies, the consensus chromosome, fitness by day. *Log*: everything that happens.
- **Debug view**: click any line of the log for the exact prompt as the model received it and its raw
  output, attempt by attempt, or for what the orchestrator was asked and what it answered.
- **The neuron viewer** (the request made with the brief). The Neuron Explorer's 3D map in the village's
  look: the same layout (layers left to right along the residual stream, each a token-mixer slab and then the
  MLP as a sheet of its neurons) and the same colour meanings (amber pushed up, magenta pushed down, cyan and
  violet firing above and below), drawn at a third of the screen's resolution with square points and hard
  lines and scaled up without smoothing. It shows every MLP neuron of the villager's model, the neurons its
  personality pushes sized by dose, and its last turn replayed token by token: per layer the neurons furthest
  from their usual activation, with the strongest of neighbouring layers joined. Drag to turn, scroll to zoom,
  click a pushed neuron for its layer, index and dose.

### What was checked

- With scripted stand-ins (`dev_web.py`): the page loads without errors, villagers walk, talk and sleep, the
  panels fill, the debug view shows prompt and output, the neuron viewer draws 34 x 10,240 neurons and replays
  a turn; the scripted village ran 12 game days (6,777 turns) at full speed without an error.
- With the real models (`python -m village --name webtest --fresh`): the six founders loaded with the
  orchestrator, their chromosomes computed at the start (the six sprites differ from the first frame), the
  village ran from the page, villagers spoke in bubbles, the debug view showed the exact prompt (`<bos><|turn>
  system ...`) and the raw call of a turn, the neuron viewer drew Suni's 42 layers x 10,240 neurons with its 64
  pushed neurons and replayed its last call token by token, and save and load answered on the live server.
  Screenshots: `docs/screenshots/village.jpg`, `neurons.jpg`.

### Not working / open

- three.js is loaded from a CDN (as in the Explorer), so the neuron viewer needs a connection; everything
  else on the page is local.
- Villagers walk in straight lines between tiles (no path finding), so a sprite may cross a house.
- The readout appears only after a villager's first sleep; the consensus and fitness after the first midnight.

## Phase 8: experiments

Code: `scripts/phase8_experiments.py` (translation, rule check, the inheritance table, the operators-only
comparison), `scripts/phase3_breed.py` (a birth in one of three modes, with the control). Results:
`bench/experiments/`. The headless mode with seeds and full event logs is `python -m village --headless N
--seed S`; every run's `events.jsonl` holds each turn with its exact messages and raw output.

### Translation

Held-out quality per species pair is phase 2's (`bench/shared_space/report.md`: cosine 0.85 across
architectures). The behaviour test, in the village setting: a founder's bias is written as its chromosome,
expressed in another species and realized as neuron pushes there, and nothing else is done. Blind, the judge
says whether a line of the second model sounds like the founder, like another founder, or like the plain
second species (chance 33%).

| founder (its species) | gemma | bolt | ministral | granite41 | wepocket | qwen-agent |
|---|---|---|---|---|---|---|
| Suni (gemma) | home | 67% | 40% | 67% | 47% | 57% |
| Mim (bolt) | 100% | home | 63% | 100% | 100% | 97% |
| Gruff (ministral) | 27% | 50% | home | 33% | 17% | 30% |
| Tink (granite41) | 50% | 67% | 27% | home | 57% | 60% |
| Pip (wepocket) | 17% | 13% | 33% | 23% | home | 27% |
| Lull (qwen-agent) | 93% | 90% | 73% | 87% | 77% | home |

Mean 56% over the thirty translations, 18 at 50% or more, language healthy in all thirty. Mim and Lull cross
into every species (63 to 100%). Pip has almost no persona to translate and sits at chance. **Gruff does not
translate well** (17 to 50%): the second model often sounds like a founder, but the judge picks the other one
it was shown, so something of a manner arrives without being the grumbler's. Why Gruff's in particular was
not looked into.

### Rule check

With all biases removed, two villagers of one species should be indistinguishable. Two bias-free villagers
answer the thirty probe lines at the village's sampling settings (different seeds); the judge sees samples of
both and must say whose line a new one is.

| species | two bias-free villagers told apart (chance 50%) | the plain species against its founder |
|---|---|---|
| gemma | 50% | 57% (Suni) |
| bolt | 45% | 95% (Mim) |
| ministral | 52% | 90% (Gruff) |
| granite41 | 50% | 88% (Tink) |
| wepocket | 50% | 53% (Pip) |
| qwen-agent | 47% | 77% (Lull) |

49% on average: without a bias the judge cannot tell two villagers of a species apart, and with one it can
(77% on average), except where the founder is faint (Pip) or weak (Suni).

### GA alone and GA plus Wisdom of Crowds

**Not run in the village.** A village day takes about half an hour of GPU time and a birth five more, so
fitness per generation over enough generations for the consensus to matter (it enters as a mutation source for
a few percent of genes per birth) is days of running for the two arms. The switch exists (`--no-woc`, same
seed), the consensus is computed and logged every village day, and in the one birth where mutation drew on it
two genes came from it.

What was run instead is the operators alone (`phase8_experiments.py woc`): the six founders' real chromosomes,
the real crossover, mutation, consensus and convergence guard, one birth a generation, the child replacing the
less fit parent, with **fitness drawn at random** because nothing here knows how a villager lives. Thirty
seeds, forty generations, the same seeds for both arms:

| | mean pairwise similarity of the chromosomes at generation 0 / 5 / 10 / 20 / 40 | generations in which the guard raised the mutation rate |
|---|---|---|
| GA alone | 0.01 / 0.18 / 0.34 / 0.58 / 0.80 | 2.5 of 40 |
| GA + consensus | 0.01 / 0.18 / 0.35 / 0.60 / 0.87 | 3.8 of 40 |

With one birth a generation in a village of six, the chromosomes converge either way (crossover does that);
the consensus makes them converge a little faster and the guard steps in a little more often. This says
nothing about fitness or rollbacks, which the brief asks for and which need the village.

### Inheritance

Six pairs born three ways (`phase3_breed.py <A> <B> <species> nature | nurture | both`; nurture only for four
of them): **nature only** is birth's step 3 and nothing else (the chromosomes crossed, expressed in the
child's species, realized; a parent of that species also crossed in directly; no test feeds back); **nurture
only** is a blank child that imitates its parents' lines, weighed by the resemblance test, for up to ten
minutes; **both** is birth as the village does it. The control is the five-way line-up: both parents, two
villagers who are neither, the plain species. Full table: `bench/experiments/inheritance.md`.

| mode | births | passed | picked as parent A / B | the weaker parent | plain species | line-up: the two parents | line-up: two unrelated villagers | cross-species passed |
|---|---|---|---|---|---|---|---|---|
| nature only | 6 | 2 | 36% / 34% | 22% | 30% | 54% | 22% | 2 of 5 |
| nurture only | 4 | 1 | 12% / 12% | 11% | 76% | 18% | 8% | 1 of 4 |
| both | 6 | 4 | 27% / 36% | 27% | 37% | 46% | 16% | 3 of 5 |

- **Nature carries the resemblance.** From the chromosomes alone a child is picked as one of its parents in
  70% of its lines and as the plain species in 30%; what nature often gets wrong is the balance (Rook x Lull:
  23% / 67%; Mim x Lull: 17% / 47%), and one parent under a quarter fails the test.
- **Nurture alone mostly does nothing in ten minutes.** Three of four blank children stayed the plain species
  (76% on average); the one that passed was born a Ministral, the species whose founder took one step and
  under three minutes.
- **Both**: the test weighs the parts nature made and four of six pass. What the test adds to nature is the
  balance; in these six, imitation on top never turned a failure into a pass.
- **Against the control**: the parents get two to three times the picks of two unrelated villagers (54% to
  22% for nature, 46% to 16% for both), in a line-up where an even split would give each of the five 20%.
  The unrelated villagers are not at zero: any manner at all resembles some villager more than the plain
  species.
- Small numbers: six births, five of them with Lull as a parent, one run each.

### Not done

- GA with and without the consensus in the village (above).
- The brief's "many births": six pairs outside the village and two in it.
- No run longer than three village days.

## After phase 8: a bigger village and a social life

The sections above describe the village as it was at each phase (30 x 20 tiles, twelve tools). Since then, at the
request of the person running it:

- **The world** is 48 x 32 tiles with thirteen places, walls that cannot be walked through, things to use, more to
  gather and make, a camera, and light that follows the clock (dawn, day, a golden late afternoon, dusk, night with
  stars and lit windows).
- **Eighteen tools.** New: `interact` (sixteen things one villager can do toward another: wave, bow, thank,
  apologize, hug, comfort, pat, cheer, high five, dance, play tag, race, share a meal, tease, glare, push; a push
  moves the other a tile), `invite` (come somewhere together), `knock` and `open_door` (a villager at home decides
  whether to let a caller in; a guest is inside that home with its owner), `make_art` (a painting, sculpture or
  carving in the workshop, a poem or story in the library, a song in the plaza; works stay on display, are seen by
  whoever looks, and the orchestrator says how each came out, from rough to masterwork).
- **Whoever something is done to answers at once**, with any tool. The two turns are one interaction and go
  through the experience system like a conversation; answered in words, it becomes a conversation that begins with
  the gesture.
- **The card** now also says where the others are, what is on display, who is at the door, and one question a day
  that goes around the village (the same for everyone); relationships are named (a friend, a rival ...). Still one
  neutral template: nothing in it says what a villager is like.
- **Lessons.** The verdict on an interaction now also names, per participant, a feeling and what the interaction
  leaves them more of from now on (more apologetic, bolder, more guarded ... or nothing), with a sentence of why.
  A lesson is a third small step on the neurons, beside reinforcement and influence: four lines that show the
  lesson against four that show its opposite, run through the villager's own model as its own speech at the moment
  it was in (`village/world/lessons.py`); the neurons that differ and write along the difference get the dose. The
  lines never enter a prompt. Language check, tool check and rollback apply as before.
- **The page** says in words what each interaction did: how it felt, what it left, why, how many neurons moved and
  for which of the three reasons; where the lessons have leaned the villager along nine scales; where its pushed
  neurons came from; its strongest genes by theme; what each villager is to each other; a gallery. Hovering a neuron
  in the explorer shows why it is pushed and what it writes toward.
- **Mim** is now DR-Tulu2 4B (new to the roster, passed the bar): Nemotron Bolt with Mim's seed repeated one apology
  whatever was said to it. A line 80% like one of the speaker's last five is refused for every villager.
- **A stall** seen at turn 344 of a live run: the neuron update after a twelve-line conversation ran twelve
  world-card rows at once, the GPU's memory overflowed into system memory and the village crawled. An update now
  runs at most three of a villager's own turns, four rows at a time.

- **Money.** Coins are earned by selling what was gathered, cooked or carved at the market, by a turn of work
  (`work`), and for works of art by how well they came out. The market (a fourteenth place) sells tools for a pastime
  (a fishing rod: fishing never fails and catches two; a basket: twice as much gathered; paints), pastimes (flute,
  kite, book), things used once (soap, tea, seeds), gifts, and eight pieces of furniture, which stand in the buyer's
  home once used there. Villagers trade with each other (`trade`, answered at once with `accept` or anything else)
  and give items or coins. Once a day a villager comes to want something from the market, or to give a friend a
  gift; getting it restores fun. Twenty-three tools. Prices and effects: `village/world/economy.py`.
- **How much is said goes by what two villagers are to each other.** A line is cut to whole sentences within 18
  words between villagers on bad terms, 40 for those who have just met, 80, 130 and 220 as they come to know and
  like each other; a conversation runs 4, 6, 8, 10 or 12 lines. The card names what each villager present is to
  the reader and states the rule as a fact of the world.
- **Moving about.** Whoever speaks to someone or does something toward them walks up to them; after looking,
  waiting, eating, working, gathering or playing a villager stands somewhere else in its place. The place a
  villager is at is no longer on offer in `move_to` (one villager had called `move_to home`, at home, all morning);
  looking or waiting three turns running puts both away for five turns; the card says how long the villager has
  been where it is.

- **A fuller economy.** Work at one place comes to pay more (a coin more for every four turns there, up to three).
  The stall holds what villagers sell to it, pays less for what it already has plenty of, and sells it on at half as
  much again, so one villager's catch is another's supper. The card shows what the others present carry, so a trade
  can be offered for it. Carried furniture is taken home and put there by using it, from anywhere.
- **Money-mindedness is a scale like the others** (unworldly to money-minded, `lessons.py`): a lesson the reader can
  name after a trade, and the lesson of buying something one had wanted. That purchase is an experience of its own,
  with nobody else in it: the state the villager was in is reinforced. The page shows, measured from what it did,
  what share of a villager's turns go on earning, buying, selling and trading.
- **Bedtimes.** Every villager has a usual bedtime (20:00 to 23:00 at first), stated on its card; past it, it can go
  to sleep however rested it is, and sleeps until morning. The habit moves a quarter of the way toward the hour it
  really went to bed, so late evenings with company make a later sleeper.
- **Making a work includes going where it is made**, and a work can be looked at up close on the page (a painting is
  drawn from the words its maker gave for what it is about).

Not measured yet: whether lessons move the personality readout in the direction they name over several village days.
