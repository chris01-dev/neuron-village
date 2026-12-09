"""The villager species (the roster the village draws from) and the orchestrator.

Villagers are loaded from the original (non-GGUF) weights with transformers and quantized to 4-bit NF4 at load time:
GGUF through llama.cpp cannot expose or push individual neurons.

Every species in the roster passed one bar, measured with the neutral draft world card and no biases
(scripts/candidates_report.py states it; bench/candidates.md lists the models that were measured):
  loads      4-bit from a class that ships with transformers (no code run from the model repo), ungated, 8k context
  calls      at least 15 of 16 tool calls parse at temperature 0.6 / top_p 0.95
  chooses    at least 38 of 40 calls valid and at least 27 of 40 fitting the situation
  converses  with a partner of another family: responsiveness at least 5.0 of 9, at most 20% repeated lines

  key          repo                                          architecture   fitting  responsive  repeats
  gemma        google/gemma-4-E4B-it                         Gemma 4        37/40    5.3         3/32     (task list)
  ministral    mistralai/Ministral-3-3B-Instruct-2512-BF16   Ministral 3    37/40    6.9         0/17     (task list)
  s5           maritaca-ai/S5-nano                           Qwen3.5        33/40    9.0         0/10     39/40 valid; see below
  bolt         nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16      Gemma 4        32/40    6.3         1/25
  granite41    ibm-granite/granite-4.1-3b                    Granite 4.1    32/40    9.0         0/12
  wepocket     tencent/WePocketModel1.0-4B                   Qwen3.5        32/40    8.1         0/12
  qwen-agent   khazarai/Qwen3.5-4B-Agentic-Coding            Qwen3.5        29/40    8.6         0/10     (task list)
  qwen35       Qwen/Qwen3.5-4B                               Qwen3.5        29/40    8.3         0/13
  neohorse     TokenRhythm/NeoHorse-1-4B                     Qwen3.5        27/40    9.0         0/17
  qwen-dist    empero-ai/Qwen3.8-4B-Distill                  Qwen3.5        27/40    8.5         0/17     (task list)
S5-nano is the one species that does not use its chat template's own tool section. That section ends "You may provide
optional reasoning for your function call in natural language BEFORE the function call", and S5 took the offer on
every turn: 94-118 tokens and 7.7 s per turn, against 2-2.6 s for the other Qwen3.5 tunes. Its thinking mode was
already off; with the neutral <tools> block instead (family "qwen35-block") a turn is 15-21 tokens and 1.7 s, and
it passes the bar again in that form (the numbers above; with the template's section it had 37/40, 6.6, 0/21).
The price: it answers a greeting with `talk` 3 times in 8 instead of 7.

An eleventh model passes and is kept in candidates.json: tencent/ContextPilot-E4B (Gemma 4; 33/40, 38/40 valid, 5.4,
5/35).

Four species of the task's own list are no longer in the roster, because they fail that bar (they stay loadable by
key from candidates.json, and moving one back is one line here):
  hermes   NousResearch/Hermes-3-Llama-3.2-3B   16/40 fitting; repeats 15 of 36 conversation lines
  phi      microsoft/Phi-4-mini-instruct        23/40; repeats 14 of 31 lines (itself the replacement for
                                                Phi-4-mini-reasoning, which chose a fitting tool 6 times in 40)
  granite  ibm-granite/granite-4.0-micro        29/40, but repeats 25 of 30 lines (it echoes what was said to it)
  smol     HuggingFaceTB/SmolLM3-3B             9/40 (it calls `look` 30 times in 40); repeats 7 of 13 lines

What the roster is not: diverse. Ten species, four architectures. Six are Qwen3.5-4B and its tunes (they share one
set of MLP sites and one neuron indexing), two are Gemma 4 E4B and a tune of it. Of 52 models measured, nothing
outside Qwen3.5, Gemma 4, Ministral 3 and Granite 4.1 passed: Llama 3.2 and its tunes, Phi-4-mini, Qwen3-4B and its
tunes, Qwen2.5, Gemma 3, Granite 4.0 and 4.2, Jamba2, Falcon-H1, Arcee AFM, Nemotron (three kinds), Nanbeige, Kanana
and SmolLM3 all fail on tool choice, on looping in conversation, or on both.

Two models define their classes in their own repos. Their code was read at the commits pinned in candidates.json
before anything was run (model definitions only: torch, transformers, math; no file, network or process calls), and
the loader runs such code at the pinned commit only:
  XHToken/Spark-X2.6-4B     written for transformers 4.57; runs here after four adaptations (tied weights declared
                            as a list, mask builders called with 4.x argument names, an activation cast that turns
                            into bytes under 4-bit weights, logits taken from the embedding table). It then fails
                            the bar: 37/40 valid (limit 38), 31/40 fitting, responsiveness 4.6 (limit 5.0), 5 of 25
                            lines repeated. With the neutral tool block instead of its own format: 13/40 fitting.
  Nanbeige/Nanbeige4.2-3B   written for transformers 4.42; loads with every weight present and then emits only
                            "<think>" tokens, quantized or not, cached or not. It cannot run on the library version
                            the rest of the roster needs.
No Inkling near 4 B parameters exists: the smallest, thinkingmachines/Inkling-2-Mini, has 26.4 B (a mixture of experts
with about 3.4 B active), roughly 15 GB in 4-bit.

Not measured: google/gemma-3-4b-it (gated; its ungated mirror was measured),
nvidia/Nemotron-Mini-4B-Instruct and swiss-ai/Apertus-v1.1-4B-Instruct (4,096-token context), google/gemma-4-E2B-it
(its MLP width changes from layer to layer, which the site code does not handle).

`files` are the allow-patterns for the download: transformers weights, config and tokenizer only (Ministral's repo
also ships the same weights a second time as consolidated.safetensors for vLLM; that copy is skipped).
"""
import json
import os
from dataclasses import dataclass, field

WEIGHTS = ["*.json", "*.jinja", "*.txt", "*.model", "model*.safetensors"]


@dataclass(frozen=True)
class Species:
    key: str            # short name used in saves, logs and sprite shapes
    repo: str           # the non-GGUF repo the weights are loaded from
    family: str         # which adapter in village/models/adapters.py lays out its MLP sites
    label: str          # shown in the UI
    files: list = field(default_factory=lambda: list(WEIGHTS))
    revision: str = None   # for a model whose code runs from its repo: the commit at which that code was read


SPECIES = {s.key: s for s in [
    Species("gemma", "google/gemma-4-E4B-it", "gemma4", "Gemma 4 E4B"),
    Species("ministral", "mistralai/Ministral-3-3B-Instruct-2512-BF16", "mistral3", "Ministral 3 3B"),
    Species("s5", "maritaca-ai/S5-nano", "qwen35-block", "S5 nano"),
    Species("bolt", "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16", "gemma4", "Nemotron 3.5 Bolt E4B"),
    Species("granite41", "ibm-granite/granite-4.1-3b", "granite4d", "Granite 4.1 3B"),
    Species("wepocket", "tencent/WePocketModel1.0-4B", "qwen35", "WePocketModel 1.0 4B"),
    Species("qwen-agent", "khazarai/Qwen3.5-4B-Agentic-Coding", "qwen35", "Qwen3.5 4B Agentic"),
    Species("qwen35", "Qwen/Qwen3.5-4B", "qwen35", "Qwen3.5 4B"),
    Species("neohorse", "TokenRhythm/NeoHorse-1-4B", "qwen35", "NeoHorse 1 4B"),
    Species("qwen-dist", "empero-ai/Qwen3.8-4B-Distill", "qwen35", "Qwen3.8 4B Distill"),
    Species("tulu", "allenai/DR-Tulu2-4B", "qwen35", "DR Tulu2 4B"),
]}

# the six that start the village: every architecture in the roster, and the fastest of the Qwen3.5 tunes
STARTING_SIX = ["gemma", "tulu", "ministral", "granite41", "wepocket", "qwen-agent"]


def _candidates():
    """Models measured for a place in the roster (bench/candidates.md has every result): the same record as a
    species, kept as data so that trying another model is one line in candidates.json and no code."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "candidates.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {k: Species(k, v["repo"], v["family"], v.get("label", k), revision=v.get("revision"))
                for k, v in json.load(f).items()}


CANDIDATES = _candidates()


def species(key):
    """A roster species or a candidate, by key."""
    return SPECIES[key] if key in SPECIES else CANDIDATES[key]


# The orchestrator / judge / neuron selector: GGUF through llama-server (it never needs hooks).
ORCH_REPO = "google/gemma-4-12B-it-qat-q4_0-gguf"
ORCH_FILE = "gemma-4-12b-it-qat-q4_0.gguf"
