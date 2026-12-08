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
from dataclasses import dataclass, field
from typing import Callable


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
    native_tools: bool = True                       # the chat template renders `tools=` itself


def _plain(block):
    return Site(block.mlp.down_proj)


def _granite(block):
    if getattr(block, "has_experts", False):
        raise RuntimeError("granite adapter: this checkpoint has MoE experts; only the dense shared MLP is supported")
    return Site(block.shared_mlp.output_linear, out_scale=float(block.residual_multiplier))


def _gemma(block):
    return Site(block.mlp.down_proj, post=getattr(block, "post_feedforward_layernorm", None))


FAMILIES = {
    # enable_thinking=False makes the template open the reply with an empty think block
    "qwen35": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|endoftext|>")),
    "llama": Family(_plain, stops=("<|im_end|>", "<|eot_id|>", "<|end_of_text|>")),
    # a reasoning tune: it thinks before every reply unless the reply is opened with an empty think block
    "phi": Family(_plain, stops=("<|end|>", "<|endoftext|>"), prefill="<think>\n\n</think>\n\n"),
    "gemma4": Family(_gemma, stops=("<turn|>", "<end_of_turn>", "<eos>")),
    "mistral3": Family(_plain, stops=("</s>",)),
    "granite": Family(_granite, stops=("<|end_of_text|>", "<|end_of_role|>")),
    "smollm3": Family(_plain, template={"enable_thinking": False}, stops=("<|im_end|>", "<|end_of_text|>")),
}
