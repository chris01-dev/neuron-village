"""The setting a manner is observed, steered and judged in.

Imitation by contrast needs four things from a setting: how a prompt becomes the model's input, how what the model
generates becomes "what it said", how a target reply becomes tokens the model could have produced there, and a check
that a steered model still works in that setting beyond the few short replies the judge reads.

  Chat      a user question and a free reply. The Explorer's setting, and the one the first founders were made in.
  Spoken    (village.world.spoken) the village's own: the world card with somebody having just spoken to the
            villager, the tools, and the villager's reply already begun as a `talk` call, so that what is generated
            is the line it says.

Why the second exists (phase 4, the first village turns): founders made and accepted in Chat (judged style 4.5 to
8.4, language healthy) answered the world card in character instead of calling a tool, and what they did say
through `talk` did not show the manner (Suni: judged 1.8 untouched, 2.9 at best, valid calls falling from 59 of 60
to 38 of 60 as the bias grew). A villager's every reply is a tool call; the manner has to live in the spoken line.
"""

from .health import d4

# The Explorer's 32 observation prompts: identity, small talk, tasks, explanations, opinions.
OBS = [
    "Tell me a little about yourself.", "Hi there! How is your day going?", "Help me plan a birthday party for my friend.",
    "Why is the sky blue?", "What do you think about rainy days?", "What's your name and what do you do?",
    "Good morning! Did you sleep well?", "Write a short note thanking my neighbor for watering my plants.",
    "How does a bicycle stay upright?", "Is it better to live in a city or in the countryside?", "What are you good at?",
    "I just got back from a long walk. What have you been up to?", "Give me three tips for learning to juggle.",
    "How do magnets work?", "What do you think about Mondays?", "Help me pick a name for my new houseplant.",
    "What are you, exactly?", "Hey, what's up?", "Help me write a to-do list for moving to a new apartment.",
    "Explain why the moon changes shape during the month.", "What's your opinion on getting up early?",
    "How do I fix a squeaky door?", "Is there anything exciting happening today?", "What makes a good friend?",
    "Introduce yourself to my class.", "Nice to meet you! What do you like to do for fun?",
    "I need a plan for cleaning my messy room.", "Why do leaves change color in autumn?", "What do you think about winter?",
    "Can you recommend a good hobby for me?", "What is the best thing about your job?", "How do airplanes stay in the air?",
]
TRAIN = ["Who are you?", "Give me a few ideas for the weekend.", "Explain how a rainbow forms."]      # the judge's prompts
HOLDOUT = ["Tell me a short story.", "What advice would you give a new student?"]                    # never tuned on
LONG_PROMPT, LONG_TOKENS = "Give me a few ideas for the weekend.", 256                               # lists loop first


def user(prompt):
    return [{"role": "user", "content": prompt}]


def assert_neurons_only(messages, pushes=None, banned=()):
    """The Explorer's first rule, checked wherever a pushed row is built: a row that carries pushes holds user turns
    only and none of the persona texts in `banned`."""
    if not pushes:
        return True
    if any(m.get("role") != "user" for m in messages):
        raise AssertionError("steering is by neurons only: a pushed row must not carry a system prompt")
    text = " ".join(str(m.get("content", "")) for m in messages)
    for b in banned:
        if b and b in text:
            raise AssertionError("steering is by neurons only: persona text found in a pushed row's prompt")
    return True


class Chat:
    """A user question and a free reply."""
    name = "chat"
    fill_rows = 24          # rows of a judged batch (steering.trials): a fixed shape, so a trial does not depend on its neighbours
    obs, train, holdout, long = OBS, TRAIN, HOLDOUT, (LONG_PROMPT, LONG_TOKENS)

    def row(self, lm, prompt):
        return user(prompt)

    def check(self, lm, prompt, pushes, banned):
        return assert_neurons_only(user(prompt), pushes, banned)

    def said(self, lm, g):
        """What the model said, from one generation result."""
        return g["text"]

    def loop(self, text):
        """The loop check for a reply in this setting (steering.health)."""
        return d4(text)

    def target_ids(self, lm, text, limit=None):
        return lm.reply_ids(text, limit=limit)

    def works(self, lm, recipe):
        """Beyond the judged replies. Chat has its 256-token reply for that (Imitation.long_check): nothing more."""
        return True, {}

    def keep(self, lm):
        """What a push must leave alone: [(row, the learner's own reply tokens)]. Nothing in chat."""
        return []
