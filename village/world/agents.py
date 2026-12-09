"""A villager's mind: whatever answers the world card with a tool call.

ModelMind is a loaded species with one villager's personality bias. Several villagers may share one loaded model
(two of one species): the bias is switched in before each reply, which costs a few small matrix products.
Scripted is a stand-in for tests and for exercising the world without a GPU.
"""
import json

from ..models.lm import TOOL_TEMP, TOOL_TOP_P
from .tools import TOOLS

TURN_TOKENS = 280      # room for a few sentences inside a talk call (120 cut lines short)


class ModelMind:
    TRACE_K = 3        # per site and token: the neurons furthest from their usual activation (the neuron viewer)

    def __init__(self, name, lm, bias, trace=False):
        self.name, self.lm, self.bias, self.trace = name, lm, bias, trace
        self.last = None            # the last reply as generated: {"messages", "ids", "raw", "n_prompt", "frames"}
        self._usual = None          # running mean activation per neuron at generated tokens [S, inter]

    def wear(self):
        """Makes this villager's bias the loaded model's personality (it may have been another villager's, or have
        changed since the last turn). A few small matrix products."""
        self.bias.apply(self.lm)

    def reply(self, messages, seed=None, tools=TOOLS, max_new=None):
        self.wear()
        frames = []

        def on_trace(step, acts):   # [S, inter]: this token's activations, before the personality push
            if self._usual is None:
                self._usual = acts.clone()
            off = acts - self._usual
            self._usual += 0.02 * off
            idx = off.abs().topk(self.TRACE_K, dim=1).indices
            frames.append((idx.cpu(), off.gather(1, idx).cpu()))

        g = self.lm.generate([messages], max_new=max_new or TURN_TOKENS, sample=(TOOL_TEMP, TOOL_TOP_P), tools=tools, seed=seed,
                             on_trace=on_trace if self.trace else None)[0]
        self.last = {"messages": messages, "ids": g["ids"], "raw": g["raw"], "n_prompt": g["n_prompt"], "frames": frames}
        return g["raw"]


class Scripted:
    """A mind that follows a function policy(messages) -> (tool name, arguments)."""

    def __init__(self, name, policy):
        self.name, self.policy, self.last = name, policy, None

    def reply(self, messages, seed=None, tools=None, max_new=None):
        out = self.policy(messages)
        if isinstance(out, str):
            return out
        tool, args = out
        return "<tool_call>" + json.dumps({"name": tool, "arguments": args}) + "</tool_call>"
