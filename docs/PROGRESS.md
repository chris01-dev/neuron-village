# Progress

One section per phase of `SPEC.md` section 11: what works, what was measured, what deviates from the
plan and why, what did not work. Raw numbers are in `bench/bringup/*.json` and `bench/history.jsonl`.

| phase | state |
|---|---|
| 0 Bring-up | done (2026-12-08) |
| 1 Steering core | next |
| 2 Shared space | |
| 3 Imitation, founders, resemblance test | |
| 4 Headless world | |
| 5 Experience changes neurons | |
| 6 Genetics in the village | |
| 7 Graphics and panels (plus the pixel-style neuron viewer) | |
| 8 Experiments and README | |

## Phase 0: bring-up

Machine: RTX 5090 (32.6 GB), Windows 11, torch 2.14.1+cu130, transformers 5.27.0, bitsandbytes 0.50.2,
llama.cpp build b13082 (CUDA 13.5).

### Repos, resolved and confirmed on the Hub (all ungated)

| species key | named in the brief | loaded from | text-only class |
|---|---|---|---|
| qwen-agent | khazarai/Qwen3.5-4B-Agentic-Coding | same | Qwen3_5ForCausalLM |
| qwen-dist | empero-ai/Qwen3.8-4B-Distill | same (its config is a Qwen3.5-4B fine-tune) | Qwen3_5ForCausalLM |
| hermes | NousResearch/Hermes-3-Llama-3.2-3B | same | LlamaForCausalLM |
| phi | Phi-4-mini-reasoning (GGUF by unsloth) | microsoft/Phi-4-mini-reasoning | Phi3ForCausalLM |
| gemma | google/gemma-4-E4B-it | same | Gemma4ForCausalLM |
| ministral | mistralai/Ministral-3-3B-Instruct-2512 (BF16 repo) | mistralai/Ministral-3-3B-Instruct-2512-BF16 | Ministral3ForCausalLM |
| granite | ibm-granite/granite-4.0-micro | same | GraniteMoeHybridForCausalLM |
| smol | SmolLM3-3B (GGUF by ggml-org) | HuggingFaceTB/SmolLM3-3B | SmolLM3ForCausalLM |
| orchestrator | google/gemma-4-12B-it-qat-q4_0-gguf | same, `gemma-4-12b-it-qat-q4_0.gguf` | llama-server |

### Per species (4-bit NF4, each measured alone in its own process)

All eight load, are hookable and pass the tool-call smoke test. Tool calls: two world-card states
(hungry in the kitchen; greeted in the plaza) x 8 samples at temperature 0.6 / top_p 0.95.

| species | VRAM | MLP sites x neurons | hidden | push in = out | dose 0.05 / 0.5 moves the residual by | tool calls | s per turn | tok/s |
|---|---|---|---|---|---|---|---|---|
| qwen-agent | 3.13 GB | 32 x 9216 | 2560 | 1.7% | 1.00 / 1.00 of the dose | 16/16 | 2.5 | 13 |
| qwen-dist | 3.13 GB | 32 x 9216 | 2560 | 1.7% | 1.00 / 1.00 | 16/16 | 1.9 | 13 |
| hermes | 2.24 GB | 28 x 8192 | 3072 | 2.4% | 1.00 / 1.00 | 16/16 | 0.8 | 28 |
| phi | 2.87 GB | 32 x 8192 | 3072 | 1.9% | 1.00 / 1.00 | 16/16 (forced opener) | 0.8 | 31 |
| gemma | 3.38 GB + 5.6 GB system RAM | 42 x 10240 | 2560 | 5.6% | 1.1-2.5 / 0.3-0.8 (saturates) | 15/16 | 2.8 | 11 |
| ministral | 2.38 GB | 26 x 9216 | 3072 | 0.7% | 1.00 / 1.00 | 16/16 | 0.9 | 28 |
| granite | 2.16 GB | 40 x 8192 | 2560 | 2.9% | 1.00 / 1.00 | 16/16 | 1.2 | 23 |
| smol | 2.01 GB | 36 x 11008 | 2048 | 2.2% | 1.00 / 1.00 | 16/16 | 1.1 | 29 |

- "push in = out": three neurons pushed at dose 0.5 at the middle site, once on the input of the down
  projection (the Explorer's pre-hook) and once as the equivalent vector on its output (the bias path).
  The number is the relative difference of the next-token logits between the two, against a push effect
  of 7 to 38 logits. It is bf16 rounding; the stored-bias path and the per-row path agree exactly (0.0).
- "dose ... moves the residual by": one neuron pushed at a small and a large dose at an early, middle
  and late site; the block's residual displacement divided by (dose x median residual norm). 1.00 means
  the dose unit of the Explorer holds exactly.

### Six villagers + orchestrator loaded together (one scheduler lock)

Starting six: **qwen-dist, hermes, gemma, ministral, granite, smol**. Reserve species (can enter
through births): qwen-agent, phi.

| | measured |
|---|---|
| six villagers at rest | 15.15 GB (3.13 + 2.22 + 3.35 + 2.35 + 2.13 + 1.97) |
| orchestrator (4 slots x 4096 tokens) | 9.21 GB |
| other processes on the card | 1.62 GB |
| card total at rest | 27.2 GB of 32.6 GB |
| peak, one villager turn on a full 8k context (8020-8036 prompt tokens) | +2.0 GB (17.14 GB torch peak) -> about 29.2 GB on the card |
| villager turn, ~1k-token card | 0.9 - 3.0 s |
| villager turn, full 8k context | 0.4 - 4.0 s |
| orchestrator verdict (schema-constrained JSON) | 0.84 s; a batch of 8 on the parallel slots: 3.9 s |

Why this six: one Qwen is enough (both are Qwen3.5-4B fine-tunes with the same sites, so the second adds
no new family), and qwen-dist answered the greeting with `talk` 8/8 where the coding tune once proposed a
family. Phi is the weakest villager: it only calls tools when its reply is opened for it, and it answered
a greeting by walking away 8/8.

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
   `embed_tokens_per_layer` (262144 x 10752) is 2.8 B = 5.6 GB in bf16, never quantized. Fully on the GPU
   the species would cost about 9 GB. The table is only indexed by token id, so it is kept in system RAM
   and only the looked-up rows go to the GPU: 3.38 GB on the GPU, 5.6 GB of RAM. (accelerate's own CPU
   offload was tried first: it copies the table to the GPU on every forward pass, 1.7 tok/s and an 8.6 GB
   peak.) The gemma-3-4b-it fallback was not needed; it is also gated, and no HF token is configured.
4. **Gemma's dose saturates.** Its MLP output passes an RMSNorm (`post_feedforward_layernorm`) before the
   residual add, and the block output is scaled by `layer_scalar`. A push therefore changes the direction
   of a fixed-norm write instead of adding to the residual: at dose 0.05 the residual moves 1.1-2.5x the
   nominal amount (the small-signal gain varies by token), at dose 0.5 only 0.3-0.8x. The site gain is
   measured per site rather than assumed, but for Gemma a dose is only linear while small. Phase 1 has to
   decide how doses are budgeted on this family; Gemma 3 has the same norm, so the fallback would not help.
5. **Phi-4-mini-reasoning**: (a) its chat template hard-codes "Your name is Phi, an AI math expert
   developed by Microsoft." in every prompt; that is identity text (rule 1), so the same template is used
   without that line. (b) It has no tool training: native `<|tool|>` list 0/16, with thinking allowed
   0/16 (still thinking after 500 tokens, 17 s), `<tools>` block 0/16; with the reply opened by
   `<tool_call>` 16/16. So on tool turns its reply starts with that tag (a format opener, no content).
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
8. **Orchestrator**: 9.2 GB, not the ~8 GB expected (context size barely matters: 24k -> 16k tokens saved
   0.2 GB). Gemma 4's template thinks by default and `--reasoning-budget 0` did not stop it; each request
   now sends `enable_thinking: false`, after which the first token's log-probabilities are the score
   digit's (needed to re-create the Explorer's expected-value judge). JSON-schema output always parses,
   but numeric `minimum`/`maximum` are not enforced by the grammar (intensity came back as 3 on a 0..1
   field), so numbers must be clamped by the caller.
9. **transformers**: `use_kernels=False` on every load (5.27 otherwise fetches a hub kernel for Qwen's
   linear attention that fails to import on Windows). Qwen's linear-attention layers therefore run the
   reference implementation, which is why the Qwens are the slowest at 13 tok/s.
10. **llama.cpp**: every recent build is tagged pre-release; b13082 is the build used.

### Not working / open

- Nothing is unsupported: all eight species pass. Weak spots are Phi (item 5) and Gemma's dose (item 4).
- Tool-call *validity* was tested, not tool *choice*: SmolLM3 answered the greeting with `look` 8/8 and
  Hermes repeated the greeting back. Whether choices are sensible is a phase 4 question.
- Headroom with everything loaded is about 3.4 GB at the 8k-context peak. Offline work that needs big
  batches or gradients (phases 2, 3) should not keep all six villagers loaded.
