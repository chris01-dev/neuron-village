"""The eight villager species and the orchestrator: which Hugging Face repo each is loaded from.

The task named GGUF repos for some species. GGUF through llama.cpp cannot expose or push individual neurons, so every
villager is loaded from the original (non-GGUF) weights with transformers and quantized to 4-bit NF4 at load time.
Resolved on the Hub API (2026-12-08), all ungated:

  species     named in the task                          loaded from                                    class
  qwen-agent  khazarai/Qwen3.5-4B-Agentic-Coding         same                                           Qwen3_5ForConditionalGeneration
  qwen-dist   empero-ai/Qwen3.8-4B-Distill               same (a Qwen3.5-4B fine-tune despite the name) Qwen3_5ForConditionalGeneration
  hermes      NousResearch/Hermes-3-Llama-3.2-3B         same                                           LlamaForCausalLM
  phi         (replaced, see below)                      microsoft/Phi-4-mini-instruct                  Phi3ForCausalLM
  gemma       google/gemma-4-E4B-it                      same                                           Gemma4ForConditionalGeneration
  ministral   mistralai/Ministral-3-3B-Instruct-2512     ...-2512-BF16 (transformers shards)            Mistral3ForConditionalGeneration
  granite     ibm-granite/granite-4.0-micro              same                                           GraniteMoeHybridForCausalLM
  smol        ggml-org/SmolLM3-3B-GGUF                   HuggingFaceTB/SmolLM3-3B                       SmolLM3ForCausalLM

The task named Phi-4-mini-reasoning for the Phi slot. It was replaced after bring-up: a math-reasoning tune without
tool training, it needed its reply opened with "<tool_call>" to call a tool at all and then chose a fitting action
in 6 of 40 trials (scripts/tool_choice.py: five card states x 8 samples), answering a greeting by walking away.
Measured as replacements on the same test, all with 40/40 valid calls:
  microsoft/Phi-4-mini-instruct           23/40 fitting; talk 8/8 when greeted, sleep 8/8 when exhausted   <- chosen
  nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16   18/40; walks away from a greeting 4/8 (a hybrid Mamba stack, 17 MLP sites)
  Qwen/Qwen3-4B-Instruct-2507             16/40; talks 16/16 when someone is there, calls `look` 24/24 when alone,
                                          and again after having looked
Not measured: XHToken/Spark-X2.6-4B and Nanbeige/Nanbeige4.2-3B need trust_remote_code (their model code is not in
transformers), google/gemma-3-4b-it is gated, nvidia/Nemotron-Mini-4B-Instruct has a 4,096-token context.

`files` are the allow-patterns for the download: transformers weights, config and tokenizer only (Ministral's repo
also ships the same weights a second time as consolidated.safetensors for vLLM; that copy is skipped).
"""
from dataclasses import dataclass, field

WEIGHTS = ["*.json", "*.jinja", "*.txt", "*.model", "model*.safetensors"]


@dataclass(frozen=True)
class Species:
    key: str            # short name used in saves, logs and sprite shapes
    repo: str           # the non-GGUF repo the weights are loaded from
    family: str         # which adapter in village/models/adapters.py lays out its MLP sites
    label: str          # shown in the UI
    files: list = field(default_factory=lambda: list(WEIGHTS))


SPECIES = {s.key: s for s in [
    Species("qwen-agent", "khazarai/Qwen3.5-4B-Agentic-Coding", "qwen35", "Qwen3.5 4B Agentic"),
    Species("qwen-dist", "empero-ai/Qwen3.8-4B-Distill", "qwen35", "Qwen3.8 4B Distill"),
    Species("hermes", "NousResearch/Hermes-3-Llama-3.2-3B", "llama", "Hermes 3 (Llama 3.2 3B)"),
    Species("phi", "microsoft/Phi-4-mini-instruct", "phi", "Phi-4 mini instruct"),
    Species("gemma", "google/gemma-4-E4B-it", "gemma4", "Gemma 4 E4B"),
    Species("ministral", "mistralai/Ministral-3-3B-Instruct-2512-BF16", "mistral3", "Ministral 3 3B"),
    Species("granite", "ibm-granite/granite-4.0-micro", "granite", "Granite 4.0 micro"),
    Species("smol", "HuggingFaceTB/SmolLM3-3B", "smollm3", "SmolLM3 3B"),
]}

# The orchestrator / judge / neuron selector: GGUF through llama-server (it never needs hooks).
ORCH_REPO = "google/gemma-4-12B-it-qat-q4_0-gguf"
ORCH_FILE = "gemma-4-12b-it-qat-q4_0.gguf"
