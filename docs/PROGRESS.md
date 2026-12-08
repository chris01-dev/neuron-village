# Progress

One section per phase of `SPEC.md` section 11: what works, what was measured, what deviates from the
plan and why, what did not work. Raw numbers are in `bench/bringup/*.json`, `bench/tool_choice/*.json`
and `bench/history.jsonl`.

| phase | state |
|---|---|
| 0 Bring-up | done (2026-12-08), revised the same day: Phi replaced, memory layout changed |
| 1 Steering core | next |
| 2 Shared space | |
| 3 Imitation, founders, resemblance test | |
| 4 Headless world | |
| 5 Experience changes neurons | |
| 6 Genetics in the village | |
| 7 Graphics and panels (plus the pixel-style neuron viewer) | |
| 8 Experiments and README | |

## Phase 0: bring-up

Machine: RTX 5090 (32,607 MiB = 31.8 GiB; all "GB" below are GiB), 64 GB system RAM, Windows 11,
torch 2.14.1+cu130, transformers 5.27.0, bitsandbytes 0.50.2, llama.cpp build b13082 (CUDA 13.5).

### Repos, resolved and confirmed on the Hub (all ungated)

| species key | named in the brief | loaded from | text-only class |
|---|---|---|---|
| qwen-agent | khazarai/Qwen3.5-4B-Agentic-Coding | same | Qwen3_5ForCausalLM |
| qwen-dist | empero-ai/Qwen3.8-4B-Distill | same (its config is a Qwen3.5-4B fine-tune) | Qwen3_5ForCausalLM |
| hermes | NousResearch/Hermes-3-Llama-3.2-3B | same | LlamaForCausalLM |
| phi | Phi-4-mini-reasoning (GGUF by unsloth) | **replaced by microsoft/Phi-4-mini-instruct** (see below) | Phi3ForCausalLM |
| gemma | google/gemma-4-E4B-it | same | Gemma4ForCausalLM |
| ministral | mistralai/Ministral-3-3B-Instruct-2512 (BF16 repo) | mistralai/Ministral-3-3B-Instruct-2512-BF16 | Ministral3ForCausalLM |
| granite | ibm-granite/granite-4.0-micro | same | GraniteMoeHybridForCausalLM |
| smol | SmolLM3-3B (GGUF by ggml-org) | HuggingFaceTB/SmolLM3-3B | SmolLM3ForCausalLM |
| orchestrator | google/gemma-4-12B-it-qat-q4_0-gguf | same, `gemma-4-12b-it-qat-q4_0.gguf` | llama-server |

### Per species (4-bit NF4, each measured alone in its own process)

All eight load, are hookable and pass the tool-call smoke test (two world-card states x 8 samples at
temperature 0.6 / top_p 0.95). "Fitting tool" is the tool-choice test described below (five states x 8).

| species | GPU resident | + output matrix while active | MLP sites x neurons | push in = out | dose 0.05 / 0.5 moves the residual by | valid calls | fitting tool | s per turn | tok/s |
|---|---|---|---|---|---|---|---|---|---|
| qwen-agent | 1.94 GB | 1.18 GB | 32 x 9216 | 1.7% | 1.00 / 1.00 of the dose | 16/16 | 29/40 | 2.5 | 15 |
| qwen-dist | 1.94 GB | 1.18 GB | 32 x 9216 | 1.7% | 1.00 / 1.00 | 16/16 | 27/40 | 2.1 | 15 |
| hermes | 1.51 GB | 0.73 GB | 28 x 8192 | 2.4% | 1.00 / 1.00 | 16/16 | 16/40 | 0.7 | 31 |
| phi (instruct) | 1.72 GB | 1.14 GB | 32 x 8192 | 4.0% | 1.00 / 1.00 | 16/16 | 23/40 | 1.0 | 29 |
| gemma | 2.13 GB (+5.6 GB system RAM) | 1.25 GB | 42 x 10240 | 5.6% | 1.1-2.5 / 0.3-0.8 (saturates) | 15/16 | 37/40 | 2.6 | 12 |
| ministral | 1.63 GB | 0.75 GB | 26 x 9216 | 0.7% | 1.00 / 1.00 | 16/16 | 37/40 | 0.9 | 30 |
| granite | 1.68 GB | 0.48 GB | 40 x 8192 | 2.9% | 1.00 / 1.00 | 16/16 | 29/40 | 1.2 | 22 |
| smol | 1.52 GB | 0.49 GB | 36 x 11008 | 2.2% | 1.00 / 1.00 | 16/16 | 9/40 | 1.1 | 25 |

- "push in = out": three neurons pushed at dose 0.5 at the middle site, once on the input of the down
  projection (the Explorer's pre-hook) and once as the equivalent vector on its output (the bias path).
  The number is the relative difference of the next-token logits between the two, against a push effect
  of 7 to 38 logits. It is bf16 rounding; the stored-bias path and the per-row path agree exactly (0.0).
- "dose ... moves the residual by": one neuron pushed at a small and a large dose at an early, middle
  and late site; the block's residual displacement divided by (dose x median residual norm). 1.00 means
  the dose unit of the Explorer holds exactly.

### Replacing Phi-4-mini-reasoning

Phi-4-mini-reasoning is a math-reasoning tune without tool training. It called a tool only when its
reply was opened with `<tool_call>` (native `<|tool|>` list 0/16, with thinking allowed 0/16 and still
thinking after 500 tokens, `<tools>` block 0/16), its template hard-codes "Your name is Phi, an AI math
expert developed by Microsoft." (identity text, rule 1), and it answered a greeting by walking away.

`scripts/tool_choice.py` was written to choose its replacement by measurement: five world-card states
with an obviously fitting action each (hungry in the kitchen with vegetables -> cook/eat; greeted ->
talk; exhausted at home at night -> sleep; asked for food while carrying meals -> give/talk; filthy at the
well -> wash), 8 samples per state.

| candidate | valid | fitting | what it does |
|---|---|---|---|
| Phi-4-mini-reasoning (the one replaced) | 40/40 (forced opener) | 6/40 | walks away from a greeting 8/8 |
| **microsoft/Phi-4-mini-instruct** (chosen) | 40/40 | 23/40 | talk 8/8 when greeted, sleep 8/8 when exhausted, offers to share 7/8; goes to gather more when hungry; looks before washing, then washes 7/8 |
| nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 | 40/40 | 18/40 | cooks or eats 7/8, but walks away from a greeting 4/8. A hybrid Mamba stack: only 17 of its 42 blocks are MLP sites |
| Qwen/Qwen3-4B-Instruct-2507 | 40/40 | 16/40 | talks 16/16 when someone is there; calls `look` 24/24 when alone and again after having looked |

Phi-4-mini-instruct needs no template surgery and no forced opener: its template takes the tool list as a
field of the system message and adds nothing else. Its one quirk is writing some calls as
`move_to {"type": "object", "properties": {"place": "garden"}}`; the tolerant parser now reads that
(valid went from 35/40 to 40/40).

Not measured: XHToken/Spark-X2.6-4B and Nanbeige/Nanbeige4.2-3B (their model code is not in
transformers and would have to be executed from the repo with `trust_remote_code`), google/gemma-3-4b-it
(gated, no HF token configured), nvidia/Nemotron-Mini-4B-Instruct (4,096-token context, the brief asks
for 8k).

### Starting six

**qwen-dist, hermes, gemma, ministral, granite, phi.** Reserve species (can enter through births):
qwen-agent, smol.

This changed from the first report (which had smol in and phi out). The tool-choice test puts SmolLM3
last of the eight (9/40: it calls `look` in 30 of 40 trials) and the new Phi above Hermes. One Qwen is
enough for the start (both are Qwen3.5-4B fine-tunes with the same sites); qwen-dist talks back to a
greeting 8/8. The test uses the draft world card, so the ranking can move once the real card exists in
phase 4; the six are a config value, not baked in.

### Memory: everything stays loaded

The first measurement was 27.2 GB at rest and about 29.2 GB at the peak of a full-context turn, on a
31.8 GB card: 2.7 GB to spare. Nothing is loaded or unloaded during play; three changes made room.

| | before | after |
|---|---|---|
| six villagers at rest | 15.15 GB | 11.67 GB (10.5 GB resident + the active villager's output matrix) |
| orchestrator | 9.21 GB (4 slots x 4096 tokens) | 7.69 GB (1 slot x 8192 tokens) |
| card total at rest (incl. 1.6-1.8 GB of other processes) | 27.2 GB | 23.0 GB |
| peak, one villager turn on a full 8k context | +2.0 GB | +1.2 GB |
| **free on the card at rest / at that peak** | **4.7 GB / 2.7 GB** | **8.9 GB / 7.7 GB** |
| handing the turn to another villager | - | 17 ms median, 45 ms max |

1. **Output matrices live in pinned RAM.** Every species ties its output matrix (hidden -> vocabulary) to
   its token embedding table, and bitsandbytes leaves it unquantized: 0.5-1.25 GB of bf16 per villager,
   5.2 GB for six, of which only the generating villager's is ever multiplied. Since only one model
   generates at a time, each matrix stays in pinned system RAM (token lookups read it there) and is copied
   to the GPU when its villager becomes the active one. Measured alternatives on qwen-dist / gemma /
   hermes / smol: an NF4 head on the GPU agrees with the exact head on the top-1 token only 93% / 96% /
   93% / 77% of the time (KL 0.017 / 0.011 / 0.008 / 0.160 nats); an int8 head 98% / 99% / 99% / 96% for
   half the saving; the copy from pinned RAM takes 23 / 25 / 15 / 10 ms and changes nothing. Outputs are
   token-for-token those of the first bring-up.
2. **The orchestrator runs with one slot in the village.** Parallel slots cost about 0.5 GB each whether
   used or not (the 6.5 GB GGUF takes 7.69 GB with one slot, 8.15 with two, 9.22 with four). A single
   verdict is as fast as before (0.9 s); a batch of 8 now takes 6.4 s instead of 3.9 s. Offline benchmarks
   that do not hold six villagers can still ask for four slots.
3. **A long prompt is read in 2048-token pieces** on the KV cache, so the working memory of a full 8k
   context is that of a 2k one (+2.0 GB -> +1.2 GB at the peak, the rest is the KV cache itself).

System RAM now holds about 11.1 GB of tables (Gemma's 5.6 GB per-layer table plus six output matrices).

### Deviations from the plan, and why

1. **Folder**: the project lives in `C:\Users\502ch\neuron village` (the folder the session was opened in),
   not `neuron-village`. The GitHub repo is `chris01-dev/neuron-village` (private).
2. **Pushes are applied on the output of the down projection**, as one vector per site, built by passing
   the sparse activation vector through the quantized down projection itself. That is section 4a's bias,
   exact for the 4-bit weights, and it costs the same for 3 or 3,000 pushed neurons. The Explorer's
   input-side pre-hook is kept (`LM.next_logits(inpush=...)`) and the two are checked against each other
   per species (table above). Addendum part A asks for the input-side per-row push to be ported in
   phase 1; that reconciliation is phase 1 work.
3. **Gemma 4 E4B's footprint**: its language model has 7.5 B parameters, of which
   `embed_tokens_per_layer` (262144 x 10752) is 2.8 B = 5.6 GB in bf16, never quantized. The table is only
   indexed by token id, so it is kept in system RAM and only the looked-up rows go to the GPU.
   (accelerate's own CPU offload was tried first: it copies the table to the GPU on every forward pass,
   1.7 tok/s and an 8.6 GB peak; its hooks also pinned a GPU copy of the vocabulary matrix and are
   removed.) The gemma-3-4b-it fallback was not needed; it is also gated.
4. **Gemma's dose saturates.** Its MLP output passes an RMSNorm (`post_feedforward_layernorm`) before the
   residual add, and the block output is scaled by `layer_scalar`. A push therefore changes the direction
   of a fixed-norm write instead of adding to the residual: at dose 0.05 the residual moves 1.1-2.5x the
   nominal amount (the small-signal gain varies by token), at dose 0.5 only 0.3-0.8x. The site gain is
   measured per site rather than assumed, but for Gemma a dose is only linear while small. Phase 1 has to
   decide how doses are budgeted on this family; Gemma 3 has the same norm, so the fallback would not help.
5. **Phi-4-mini-reasoning was replaced by Phi-4-mini-instruct** (section above).
6. **Hermes and Granite use the neutral `<tools>` block** instead of a template-rendered tool list.
   Hermes' template has no tool section at all (first attempt with a generic instruction: 3/16; with the
   `<tools>` form it was trained on: 16/16). Granite's template renders tools but adds "You are a helpful
   assistant with access to the following tools ..." (identity text); the block gives 16/16 without it.
7. **The world card goes in the system role.** With no system message, Granite, Ministral and SmolLM3
   insert their vendor system prompt ("You are a helpful assistant ...", "You are Ministral ... Le Chat",
   "You are a helpful AI assistant named SmolLM"). Supplying the card as the system message replaces all
   three. SmolLM3 still prints a metadata header (knowledge cutoff, today's date, reasoning mode) and Qwen
   prints format reminders for tool calls; neither describes the model. The phase 4 rule test will check
   the fully rendered prompt of every species, not only the card template.
8. **Orchestrator**: Gemma 4's template thinks by default and `--reasoning-budget 0` did not stop it; each
   request now sends `enable_thinking: false`, after which the first token's log-probabilities are the
   score digit's (needed to re-create the Explorer's expected-value judge). JSON-schema output always
   parses, but numeric `minimum`/`maximum` are not enforced by the grammar (intensity came back as 3 on a
   0..1 field), so numbers must be clamped by the caller.
9. **transformers**: `use_kernels=False` on every load (5.27 otherwise fetches a hub kernel for Qwen's
   linear attention that fails to import on Windows). Qwen's linear-attention layers therefore run the
   reference implementation, which is why the Qwens are the slowest at 15 tok/s.
10. **llama.cpp**: every recent build is tagged pre-release; b13082 is the build used.

### Not working / open

- All eight species pass bring-up. The weak spot left is Gemma's dose (item 4).
- **Tool choice is uneven with the draft card.** Gemma and Ministral pick a fitting tool 37/40; Hermes
  16/40 (it gathers or waits when alone) and SmolLM3 9/40 (it looks). The card already states everything
  `look` returns, and three species still call it first, so the real card (phase 4) should be checked
  against this test before the village is built on it.
- **Stress case**: with the context stuffed to 8k tokens of one repeated memory line, Hermes and Phi each
  produced one unparseable call (single sample). That was a memory measurement, not a realistic prompt;
  the retry rule of section 7 covers it.
