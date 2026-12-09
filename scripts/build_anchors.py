"""Builds the anchor corpus: about 3,000 short lines of speech in many voices, moods and situations, sorted into the
24 themes of village/shared_space/themes.py. Run once; the result, village/shared_space/anchors.jsonl, is in git.

    uv run python scripts/build_anchors.py

Two sources:
  - allenai/soda (CC BY 4.0): everyday social dialogues. Single utterances of 4-22 words are sampled, at most two
    per dialogue, and the orchestrator sorts each into one theme or "none" (schema-constrained, ten lines per call).
    Up to PER_SODA lines per theme are kept.
  - the orchestrator itself writes the rest of each theme's PER_THEME lines, asked for a different voice or mood
    each time, so that themes rare in SODA (teasing, daydream, refusal ...) are as full as common ones.

The anchors are ordinary speech. Nothing in them describes a villager, and no villager is ever shown them as a
prompt: each species only reads them, as text, to give every species the same set of reference points.
"""
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, ".")
from village.models.orchestrator import Orchestrator  # noqa: E402
from village.shared_space.themes import NAMES, THEMES  # noqa: E402

OUT = os.path.join("village", "shared_space", "anchors.jsonl")
PER_THEME, PER_SODA, CANDIDATES = 125, 85, 9000
VOICES = ["cheerful and chatty", "shy and soft-spoken", "grumpy and blunt", "curious, full of questions", "playful and teasing",
          "calm and dreamy", "formal and polite", "tired and slow", "bold and loud", "gentle and patient"]


def clean(line):
    line = re.sub(r"\s+", " ", str(line)).strip().strip('"').strip()
    return line if line and line.isascii() else None


def soda_lines(rng):
    from datasets import load_dataset
    out, seen = [], set()
    for d in load_dataset("allenai/soda", split="train", streaming=True).shuffle(seed=0, buffer_size=20000):
        names = {s for s in d["speakers"]}
        picks = [u for u in d["dialogue"] if 4 <= len(u.split()) <= 22 and not any(n in u for n in names)]
        for u in rng.sample(picks, min(2, len(picks))):
            u = clean(u)
            if u and u.lower() not in seen:
                seen.add(u.lower())
                out.append(u)
        if len(out) >= CANDIDATES:
            break
    return out


def classify(orch, lines):
    """One theme per line, or "none": ten lines per call, eight calls at a time on the parallel slots."""
    schema = {"type": "object", "properties": {"themes": {"type": "array", "minItems": 10, "maxItems": 10,
              "items": {"type": "string", "enum": NAMES + ["none"]}}}, "required": ["themes"], "additionalProperties": False}
    legend = "\n".join(f"- {k}: {v}" for k, v in THEMES.items())
    lines = lines[:len(lines) // 10 * 10]
    labels = []
    for lo in range(0, len(lines), 80):
        chunks = [lines[i:i + 10] for i in range(lo, min(len(lines), lo + 80), 10)]
        prompts = [f"Themes:\n{legend}\n- none: fits no theme clearly\n\nSort each line of speech into the one theme that fits "
                   "it best. Answer as JSON with one theme per line, in order.\n\n"
                   + "\n".join(f"{j + 1}. {t}" for j, t in enumerate(c)) for c in chunks]
        for res in orch.chat_many(prompts, schema=schema, max_tokens=120):
            labels += res["json"]["themes"]
        if lo % 800 == 0:
            print(f"  classified {len(labels)}/{len(lines)}", flush=True)
    return labels


def write(orch, theme, n, have, rng):
    """n new lines for a theme, a different voice asked for in every call."""
    schema = {"type": "object", "properties": {"lines": {"type": "array", "minItems": 12, "maxItems": 12, "items": {"type": "string"}}},
              "required": ["lines"], "additionalProperties": False}
    out, seen, tries = [], {h.lower() for h in have}, 0
    while len(out) < n and tries < 30:
        voice = VOICES[tries % len(VOICES)]
        tries += 1
        res = orch.chat(f"Write 12 different short lines of speech (5 to 18 words each) that someone might say out loud. Theme: "
                        f"{theme} ({THEMES[theme]}). The speaker is {voice}. Everyday situations in a small village: homes, a "
                        "kitchen, a garden, a well, a plaza, a playground, a pond. No names, no quotation marks, plain English. "
                        "Answer as JSON.", schema=schema, max_tokens=500, temperature=0.9)
        for line in res["json"]["lines"]:
            line = clean(line)
            if line and 4 <= len(line.split()) <= 22 and line.lower() not in seen:
                seen.add(line.lower())
                out.append(line)
    return out[:n]


def main():
    rng = random.Random(0)
    t0 = time.time()
    orch = Orchestrator(slots=4, ctx_per_slot=4096).start()
    lines = soda_lines(rng)
    print(f"{len(lines)} candidate lines from SODA ({time.time() - t0:.0f} s)", flush=True)
    labels = classify(orch, lines)
    by = {t: [] for t in NAMES}
    for line, lab in zip(lines, labels):   # zip stops at the classified ones
        if lab in by and len(by[lab]) < PER_SODA:
            by[lab].append(line)
    rows = []
    for theme in NAMES:
        new = write(orch, theme, PER_THEME - len(by[theme]), by[theme], rng)
        rows += [{"text": t, "theme": theme, "source": "soda"} for t in by[theme]]
        rows += [{"text": t, "theme": theme, "source": "orchestrator"} for t in new]
        print(f"  {theme}: {len(by[theme])} from SODA + {len(new)} written", flush=True)
    orch.stop()
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} anchors in {len(NAMES)} themes -> {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
