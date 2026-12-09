"""A villager's mind: whatever answers the world card with a tool call.

ModelMind is a loaded species with one villager's personality bias. Several villagers may share one loaded model
(two of one species): the bias is switched in before each reply, which costs a few small matrix products.
Scripted is a stand-in for tests and for exercising the world without a GPU.
"""
import json

from ..models.lm import TOOL_TEMP, TOOL_TOP_P
from .tools import TOOLS

TURN_TOKENS = 120


class ModelMind:
    def __init__(self, name, lm, bias):
        self.name, self.lm, self.bias = name, lm, bias
        self.last = None            # the last reply as generated: {"messages", "ids", "raw", "n_prompt"}

    def wear(self):
        """Makes this villager's bias the loaded model's personality (it may have been another villager's, or have
        changed since the last turn). A few small matrix products."""
        self.bias.apply(self.lm)

    def reply(self, messages, seed=None):
        self.wear()
        g = self.lm.generate([messages], max_new=TURN_TOKENS, sample=(TOOL_TEMP, TOOL_TOP_P), tools=TOOLS, seed=seed)[0]
        self.last = {"messages": messages, "ids": g["ids"], "raw": g["raw"], "n_prompt": g["n_prompt"]}
        return g["raw"]


class Scripted:
    """A mind that follows a function policy(messages) -> (tool name, arguments)."""

    def __init__(self, name, policy):
        self.name, self.policy, self.last = name, policy, None

    def reply(self, messages, seed=None):
        out = self.policy(messages)
        if isinstance(out, str):
            return out
        tool, args = out
        return "<tool_call>" + json.dumps({"name": tool, "arguments": args}) + "</tool_call>"
