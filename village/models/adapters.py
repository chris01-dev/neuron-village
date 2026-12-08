"""One small adapter per model family: where its "MLP sites" are and how its chat template is driven.

A site is one MLP block's down projection. Its INPUT is the vector of neuron activations (act(gate) * up), so reading
is exact there, and pushing neuron n by a constant c is exactly adding c * W_down[:, n] to its OUTPUT. The families
differ in what happens between that output and the residual stream, which is what `post` and `out_scale` record:

  family    blocks              down projection             between the MLP output and the residual
  qwen35    model.layers        mlp.down_proj               nothing (h = h + mlp)
  llama     model.layers        mlp.down_proj               nothing
  phi       model.layers        mlp.down_proj               nothing (gate and up come from one fused gate_up_proj,
                                                            but the down projection's input is still up * act(gate))
  smollm3   model.layers        mlp.down_proj               nothing
  mistral3  model.layers        mlp.down_proj               nothing
  granite   model.layers        shared_mlp.output_linear    x residual_multiplier (config), no experts in "micro"
  gemma4    model.layers        mlp.down_proj               post_feedforward_layernorm (an RMSNorm on the MLP output)

For Gemma the push is therefore not a plain addition to the residual: it passes the post-MLP norm. The LM class
measures each site's gain through whatever sits there (see LM._measure_sites), so a dose means the same thing in every
family: a fraction of the median residual norm leaving the block.

Multimodal checkpoints (Qwen3.5, Gemma 4, Ministral 3) are loaded with their text-only CausalLM class from
config.text_config, so the vision and audio towers are never put on the GPU.
"""
import json
from dataclasses import dataclass, field
from typing import Callable


def tools_block(tools):
    """The neutral instruction that stands in for a chat template's own tool rendering: the schemas inside
    <tools></tools> and the <tool_call> convention (the form Hermes was trained on, and the one ChatML-family models
    know best). It says how to call, nothing about how to behave."""
    return ("You are provided with function signatures within <tools></tools> XML tags. Each turn, call exactly one "
            "function. Do not make assumptions about what values to plug into functions.\n<tools>\n"
            + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
            + "\n</tools>\nFor the function call, return a JSON object with the function name and arguments within "
            "<tool_call></tool_call> XML tags as follows:\n<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-dict>}\n</tool_call>')


@dataclass(frozen=True)
class Site:
    down: object                 # the nn.Linear whose input is the neuron activations
    post: object = None          # module applied to the MLP output before the residual add (Gemma's RMSNorm)
    out_scale: float = 1.0       # constant factor on the MLP output before the residual add (Granite)


@dataclass(frozen=True)
class Family:
    site: Callable                                  # block -> Site
    template: dict = field(default_factory=dict)    # extra kwargs for apply_chat_template
    stops: tuple = ()                               # end-of-turn token strings besides the tokenizer's eos
    prefill: str = ""                               # text appended after the generation prompt (skips thinking)
    chat_template: str = None                       # replaces the tokenizer's template (see PHI_TEMPLATE)
    tools: str = "template"                         # "template": the chat template renders `tools=` itself;
                                                    # "block": tools_block() is appended to the system message
    tool_prefill: str = ""                          # opens the reply on tool-calling turns (see "phi" below)
    key_mapping: dict = None                        # checkpoint key renames for the text-only class
    cpu_modules: tuple = ()                         # submodules of the text model kept in system RAM (lookup tables)


def _plain(block):
    return Site(block.mlp.down_proj)


def _granite(block):
    if getattr(block, "has_experts", False):
        raise RuntimeError("granite adapter: this checkpoint has MoE experts; only the dense shared MLP is supported")
    return Site(block.shared_mlp.output_linear, out_scale=float(block.residual_multiplier))


def _gemma(block):
    # after the MLP: post_feedforward_layernorm, the residual add, a small per-layer-input sub-block, and the whole
    # hidden state times layer_scalar (a buffer from the checkpoint)
    if getattr(block, "enable_moe_block", False):
        raise RuntimeError("gemma adapter: this checkpoint has an MoE block; only the dense MLP is supported")
    return Site(block.mlp.down_proj, post=block.post_feedforward_layernorm, out_scale=float(block.layer_scalar))


# Phi-4-mini-reasoning's own template opens every prompt with a fixed line ("Your name is Phi, an AI math expert
# developed by Microsoft."). That is text describing who the model is, which no villager may receive (rule 1), so
# the same template is used without that line.
PHI_TEMPLATE = (
    "{{ '<|system|>' }}{% for message in messages %}{% if message['role'] == 'system' %}{{ message['content'] }}"
    "{% if 'tools' in message and message['tools'] is not none %}{{ '<|tool|>' + message['tools'] + '<|/tool|>' }}"
    "{% endif %}{% endif %}{% endfor %}{{ '<|end|>' }}{% for message in messages %}{% if message['role'] != 'system' %}"
    "{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% else %}{{ eos_token }}{% endif %}")

# multimodal checkpoint -> text-only class: where each checkpoint keeps its language model
GEMMA_KEYS = {r"^model\.language_model\.": "model."}
MISTRAL_KEYS = {r"^language_model\.": ""}


FAMILIES = {
    # enable_thinking=False makes the template open the reply with an empty think block
    "qwen35": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|endoftext|>")),
    # Hermes 3's template is plain ChatML without a tool section; its tool format is the <tools> block
    "llama": Family(_plain, stops=("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"), tools="block"),
    # A reasoning tune without tool training: it thinks before every reply unless the reply is opened with an
    # empty think block. Measured on two card states x 8 samples at temperature 0.6: Phi-4-mini's native
    # <|tool|> list 0/16 valid calls (prose about which tool would be best); the same with thinking allowed 0/16
    # (still thinking after 500 tokens, 17 s); the <tools> block 0/16; the <tools> block with the reply opened
    # by "<tool_call>" 16/16 in 30-60 tokens. So on tool turns its reply starts with that tag.
    "phi": Family(_plain, stops=("<|end|>", "<|endoftext|>"), prefill="<think>\n\n</think>\n\n",
                  chat_template=PHI_TEMPLATE, tools="block", tool_prefill="<tool_call>\n"),
    # E4B carries a second embedding table, embed_tokens_per_layer: 262144 x 10752 = 2.8 B parameters, 5.6 GB in
    # bf16, more than the rest of the 4-bit model together. It is only ever indexed by token id, so it stays in
    # system RAM and each lookup's rows are sent to the GPU.
    "gemma4": Family(_gemma, stops=("<turn|>", "<end_of_turn>", "<eos>"), key_mapping=GEMMA_KEYS,
                     cpu_modules=("model.embed_tokens_per_layer",)),
    "mistral3": Family(_plain, stops=("</s>",), key_mapping=MISTRAL_KEYS),
    # Granite's template renders tools itself, but it also adds "You are a helpful assistant with access to the
    # following tools ..." after the system message: text about who the model is (rule 1). The neutral <tools> block
    # has the same call format without that sentence (16/16 valid calls either way).
    "granite": Family(_granite, stops=("<|end_of_text|>", "<|end_of_role|>"), tools="block"),
    "smollm3": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|end_of_text|>")),
}
