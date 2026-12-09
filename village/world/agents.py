"""A villager's mind: whatever answers the world card with a tool call.

ModelMind is a loaded species with one villager's personality bias. Several villagers may share one loaded model
(two of one species): the bias is switched in before each reply, which costs a few small matrix products.
Scripted is a stand-in for tests and for exercising the world without a GPU.
"""
import json
import re

from ..models.lm import TOOL_TEMP, TOOL_TOP_P
from .tools import TOOLS

FIRST_LOOK = 36        # tokens after which a reply must have begun its tool call to go on
TURN_TOKENS = 280      # room for a few sentences inside a talk call (120 cut lines short)


def begun(raw, tools):
    """Has this reply, a few dozen tokens in, begun a tool call? A call marker of any species, an opening brace, a
    tool's name, or thinking that is still open (it has not had its say yet)."""
    text = raw.lstrip()
    if "<think>" in text and "</think>" not in text:
        return True
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).lstrip()
    names = "|".join(re.escape(t["function"]["name"]) for t in (tools or TOOLS))
    return bool(re.search(r"<tool_call|\[TOOL_CALLS\]|<\|?tool|<function|```|\{\s*\"", text[:400]) or re.match(rf"(call:)?\s*({names})(?![a-z_])", text))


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

        # A reply is given a short first look. One that has begun a tool call by then runs on to its end; one that
        # has not is rambling, and is stopped there (a villager was seen writing six hundred characters with no call in
        # them, thirty seconds a turn, while another's whole turn took half a second).
        room, kw = max_new or TURN_TOKENS, dict(sample=(TOOL_TEMP, TOOL_TOP_P), tools=tools, seed=seed, on_trace=on_trace if self.trace else None)
        head = self.lm.ids_of(messages, tools)
        g = self.lm.generate([head], max_new=min(FIRST_LOOK, room), **kw)[0]
        ids, raw = list(g["ids"]), g["raw"]
        if not g["done"] and room > FIRST_LOOK and begun(raw, tools):
            g = self.lm.generate([head + ids], max_new=room - len(ids), **kw)[0]
            ids += g["ids"]
            raw = self.lm.tok.decode(ids, skip_special_tokens=False)
        self.last = {"messages": messages, "ids": ids, "raw": raw, "n_prompt": len(head), "frames": frames}
        return raw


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
