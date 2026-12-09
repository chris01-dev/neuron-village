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
    tools: str = "template"                         # "template": the chat template renders `tools=` itself;
                                                    # "block": tools_block() is appended to the system message;
                                                    # "system_field": a JSON `tools` field of the system message
    remote_code: bool = False                       # the model class is defined in the repo, not in transformers:
                                                    # it is loaded only at the species' pinned, reviewed revision
    head_from_embedding: bool = False               # the model computes logits from its embedding table directly
    fresh_cache: bool = False                       # hand the model an empty DynamicCache instead of None
    template_edit: tuple = None                     # (text, replacement) applied to the chat template at load
    patch: Callable = None                          # model -> None, applied once after loading (see _spark_4bit)
    blank_system: bool = False                      # a row without a system message gets an empty one (see "mistral3")
    system_note: str = ""                           # a mode switch the model reads in the system message
    key_mapping: dict = None                        # checkpoint key renames for the text-only class
    cpu_modules: tuple = ()                         # submodules of the text model kept in system RAM (lookup tables)


def _plain(block):
    return Site(block.mlp.down_proj)


def _spark_4bit(model):
    """Spark's decoder layer casts its activations to `self.mlp.gate_proj.weight.dtype` before attention and before
    the MLP. Under 4-bit quantization that weight is the packed storage (uint8), so the activations became bytes
    ("baddbmm not implemented for Byte"). Each layer gets the same forward with the cast going to bfloat16, the
    dtype the checkpoint was trained and saved in; nothing else differs from the repo's code."""
    import types

    import torch

    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None,
                cache_position=None, position_ids=None, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states).to(torch.bfloat16)
        hidden_states, _ = self.self_attn(hidden_states=hidden_states, position_embeddings=position_embeddings,
                                          attention_mask=attention_mask, past_key_values=past_key_values,
                                          cache_position=cache_position, position_ids=position_ids)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states).to(torch.bfloat16)
        return residual + self.mlp(hidden_states)

    for layer in model.base_model.layers:
        layer.forward = types.MethodType(forward, layer)


def _granite_dense(block):
    # Granite 4.1 / 4.2 (GraniteForCausalLM): a plain gated MLP, the MLP output times residual_multiplier
    return Site(block.mlp.down_proj, out_scale=float(block.residual_multiplier))


def _granite(block):
    if getattr(block, "has_experts", False):
        raise RuntimeError("granite adapter: this checkpoint has MoE experts; only the dense shared MLP is supported")
    return Site(block.shared_mlp.output_linear, out_scale=float(block.residual_multiplier))


def _gemma(block):
    # after the MLP: post_feedforward_layernorm, the residual add, a small per-layer-input sub-block, and the whole
    # hidden state times layer_scalar (a buffer from the checkpoint)
    if getattr(block, "enable_moe_block", False):
        raise RuntimeError("gemma adapter: this checkpoint has an MoE block; only the dense MLP is supported")
    return Site(block.mlp.down_proj, post=block.post_feedforward_layernorm,
                out_scale=float(getattr(block, "layer_scalar", 1.0)))   # Gemma 3 has the norm but no layer_scalar


# multimodal checkpoint -> text-only class: where each checkpoint keeps its language model
GEMMA_KEYS = {r"^model\.language_model\.": "model."}
MISTRAL_KEYS = {r"^language_model\.": ""}


FAMILIES = {
    # enable_thinking=False makes the template open the reply with an empty think block
    "qwen35": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|endoftext|>")),
    # Hermes 3's template is plain ChatML without a tool section; its tool format is the <tools> block
    # the same model family with the neutral <tools> block instead of the template's own tool section, which
    # ends "You may provide optional reasoning for your function call in natural language BEFORE the function
    # call": S5-nano takes that offer on every turn (see registry.py)
    "qwen35-block": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|endoftext|>"), tools="block"),
    # the same model family with the neutral <tools> block instead of the template's own tool section, which
    # ends "You may provide optional reasoning for your function call in natural language BEFORE the function
    # call": S5-nano takes that offer on every turn (see registry.py)
    "qwen35-block": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|endoftext|>"), tools="block"),
    "llama": Family(_plain, stops=("<|im_end|>", "<|eot_id|>", "<|end_of_text|>"), tools="block"),
    # Phi-4-mini-instruct: its template takes the tool list as a JSON string field of the system message and
    # renders it as <|tool|>...<|/tool|>; nothing else is added. (Phi-4-mini-reasoning, first in this slot, had a
    # template that opened every prompt with "Your name is Phi, an AI math expert developed by Microsoft." and
    # called a tool only when its reply was opened with "<tool_call>": see registry.py for why it was replaced.)
    "phi": Family(_plain, stops=("<|end|>", "<|endoftext|>"), tools="system_field"),
    # E4B carries a second embedding table, embed_tokens_per_layer: 262144 x 10752 = 2.8 B parameters, 5.6 GB in
    # bf16, more than the rest of the 4-bit model together. It is only ever indexed by token id, so it stays in
    # system RAM and each lookup's rows are sent to the GPU.
    "gemma4": Family(_gemma, stops=("<turn|>", "<end_of_turn>", "<eos>"), key_mapping=GEMMA_KEYS,
                     cpu_modules=("model.embed_tokens_per_layer",)),
    # Without a system message Ministral's template writes its vendor one ("You are Ministral-3-3B-Instruct-2512, a
    # Large Language Model (LLM) created by Mistral AI ... You power an AI assistant called Le Chat ... The current
    # date is ..."). In the village the world card takes that place; in the offline rows that have no system message
    # (steering, probes) an empty one does, so no row ever carries text about who the model is (rule 1).
    "mistral3": Family(_plain, stops=("</s>",), key_mapping=MISTRAL_KEYS, blank_system=True),
    # Granite's template renders tools itself, but it also adds "You are a helpful assistant with access to the
    # following tools ..." after the system message: text about who the model is (rule 1). The neutral <tools> block
    # has the same call format without that sentence (16/16 valid calls either way).
    "granite": Family(_granite, stops=("<|end_of_text|>", "<|end_of_role|>"), tools="block"),
    # families of the candidates in candidates.json
    # its reasoning mode is switched by a phrase in the system message; without "detailed thinking off" it opens
    # every reply with <think> and had not reached a tool call after 120 tokens (0/16)
    "nemo-llama": Family(_plain, stops=("<|eot_id|>", "<|end_of_text|>"), system_note="detailed thinking off"),
    "nanbeige": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|endoftext|>")),
    # like Granite 4.0, the 4.1 template adds "You are a helpful assistant with access to the following tools"
    # when it renders tools itself (rule 1), so the neutral block is used; measured again with it
    "granite4d": Family(_granite_dense, template={"enable_thinking": False, "thinking": False},
                        stops=("<|im_end|>", "<|end_of_text|>", "<|end_of_role|>"), tools="block"),
    "gemma3": Family(_gemma, stops=("<end_of_turn>", "<eos>"), key_mapping=MISTRAL_KEYS, tools="block"),
    "jamba": Family(lambda block: Site(block.feed_forward.down_proj), stops=("<|im_end|>", "<|endoftext|>")),
    "dory": Family(_plain, stops=("<|im_end|>", "<|endoftext|>", "<|eot_id|>")),
    "afm": Family(_plain, stops=("<|im_end|>", "<|end_of_text|>"), tools="block"),
    # Two models whose classes ship in their own repos. Both files were read at the pinned commits before anything
    # was run: model definitions only (torch, transformers, math; no file, network or process calls).
    # Spark 2.5: a conventional gated MLP (gelu); its forward multiplies by the embedding table itself, so the
    # output matrix swap needs an lm_head built on that table.
    # Its template opens every system block with "you are a helpful assistant." (rule 1): that line is removed.
    "spark": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|endoftext|>"),
                    remote_code=True, head_from_embedding=True, patch=_spark_4bit,
                    template_edit=("you are a helpful assistant.", "")),
    "spark-block": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|endoftext|>"),
                          remote_code=True, head_from_embedding=True, patch=_spark_4bit,
                          template_edit=("you are a helpful assistant.", ""), tools="block"),
    # Nanbeige 4.2 runs its 22 layers twice ("num_loops": 2) and converts a missing cache through an API that 5.x
    # no longer has; given an empty cache object it skips that conversion.
    "nanbeige42": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|endoftext|>"),
                         remote_code=True, fresh_cache=True),
    "mistral3-text": Family(_plain, stops=("</s>",)),   # a Ministral 3 checkpoint saved as its text model only
    "qwen3": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|end_of_text|>", "<|endoftext|>")),
    # Falcon-H1 runs Mamba and attention in parallel in every block, then a gated MLP whose output is scaled
    "falcon-h1": Family(lambda block: Site(block.feed_forward.down_proj, out_scale=float(block.feed_forward.down_multiplier)),
                        stops=("<|im_end|>", "<|end_of_text|>", "<|endoftext|>")),
    "llama32": Family(_plain, stops=("<|eot_id|>", "<|end_of_text|>", "<|eom_id|>")),
    "smollm3": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|end_of_text|>")),
}
