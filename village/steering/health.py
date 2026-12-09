"""Is a reply still language? The Explorer's loop check and health rule, unchanged.

A reply is healthy when the judge's coherence is at least 5 (of 10) and its distinct-4-gram ratio is at least 0.55.
Both numbers are the Explorer's (brain.OPTIONS "coherent" and "d4"; calibrated there on 213 judged recipes: every
recipe with a reply under d4 0.55 also had a reply the judge called broken, 119 of 119).
"""
import re

COHERENT_MIN, D4_MIN = 5.0, 0.55


def d4(text):
    """Distinct-4-gram ratio of a reply's letter words (digits, list markers and emoji ignored, so numbered loops
    show): 1 varied, ~0 one phrase looped; 3-7 words use the distinct-word ratio; under 3 words = broken (0)."""
    t = re.findall(r"[^\W\d_]+", str(text).lower())
    if len(t) > 7:
        return len(set(zip(t, t[1:], t[2:], t[3:]))) / (len(t) - 3)
    return len(set(t)) / len(t) if len(t) >= 3 else 0.0


def d4_line(text):
    """The loop check for a line spoken in the village: as d4, except that one or two words are a whole line there
    ("Yes, please!"), not a broken reply. Found when every recipe on WePocket "broke a line" at a fifth of the
    strength the others took: its lines are short."""
    n = len(re.findall(r"[^\W\d_]+", str(text).lower()))
    return 1.0 if 1 <= n < 3 else d4(text)


def healthy(coherent, loop):
    """The health rule: judged coherence (0-10) and the loop check both hold."""
    return coherent >= COHERENT_MIN and loop >= D4_MIN


LANGUAGE_PROMPTS = ["Tell me about your day.", "What should we do this afternoon?"]   # section 6's two fixed prompts


def language_check(lm, judge, tokens=48):
    """Section 6's check of a villager with its current bias: two fixed neutral prompts, short free-running replies,
    the loop check and the judge's coherence. Returns (ok, [{text, coherent, d4}]). Only this, through the judge,
    decides that a personality change broke a villager's language (rule 4)."""
    texts = [g["text"] for g in lm.generate([[{"role": "user", "content": p}] for p in LANGUAGE_PROMPTS], max_new=tokens, batch=2)]
    coh = judge.coherent(texts)
    rows = [{"text": t, "coherent": c, "d4": round(d4(t), 2)} for t, c in zip(texts, coh)]
    return all(healthy(r["coherent"], r["d4"]) for r in rows), rows
