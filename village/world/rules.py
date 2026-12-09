"""Rule 1, checked where it counts: on the prompt exactly as a villager's model receives it.

The world card is one neutral template (card.py, tested without models). But a chat template can add text of its own
(a vendor identity line, a default system prompt, its own way of presenting tools), and that text reaches the model
too. So the check runs on the fully rendered prompt of every species: take the card's own text out, and what is left
(the scaffold) must not describe or instruct a manner, and must not tell the model who it is.
"""
import re

from .card import PERSONALITY_WORDS

# Role markers of chat templates ("<|im_start|>assistant", "<|start_of_role|>"): structure, not description. A vendor
# line such as "You are a helpful assistant" is still caught, by "helpful" and by the identity pattern.
STRUCTURAL = {"assistant", "role"}
IDENTITY = re.compile(r"\byou are (an?|the)\b", re.IGNORECASE)


def scaffold(rendered, messages):
    """The rendered prompt with the card's own text removed: what the chat template and the tool rendering added."""
    out = rendered
    for m in messages:
        for part in sorted((p.strip() for p in m["content"].split("\n") if p.strip()), key=len, reverse=True):
            out = out.replace(part, " ")
    return out


def violations(rendered, messages):
    """What in a rendered prompt breaks rule 1 (an empty list when nothing does)."""
    text = scaffold(rendered, messages)
    low = text.lower()
    found = [f"word {w!r}" for w in PERSONALITY_WORDS if w not in STRUCTURAL and re.search(r"\b" + re.escape(w) + r"\b", low)]
    hit = IDENTITY.search(text)
    if hit:
        found.append(f"identity line: ...{text[max(0, hit.start() - 30):hit.end() + 50]!r}...")
    return found
