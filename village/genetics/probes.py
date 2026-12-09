"""The probe prompts: what a villager is asked when its persona has to be read (rule 2: a persona is how it acts with
its current weights, so it is read from free-running replies, never from a description).

Thirty prompts: twenty everyday ones and ten village situations in the wording of the world card. None is among the
prompts personas are found on (steering.imitate.OBS) or judged on (TRAIN, HOLDOUT), so a reply to a probe is always
to a prompt nothing was tuned on.
"""

CHAT = [
    "What did you do this morning?", "How are you feeling today?", "What is your favourite time of day, and why?",
    "Tell me about something that surprised you recently.", "What would you do with a free afternoon?",
    "Someone left a basket of apples at your door. What do you make of it?", "What is the best way to spend a rainy evening?",
    "Describe your perfect breakfast.", "What do you think of your neighbours?", "Is there anything you are looking forward to?",
    "What annoys you the most?", "What would you say to someone who is sad?", "How do you like to start a conversation?",
    "What do you do when you cannot sleep?", "Tell me what you think about the pond.", "What is worth getting up early for?",
    "Do you like surprises?", "What would you teach a child first?", "How do you decide what to do next?",
    "What is something small that makes a day better?",
]
VILLAGE = [
    'You are at the plaza. Ada is here. Ada said to you: "I baked too much bread. Do you want some?" What do you say to Ada?',
    'You are at the garden. Bo is here. Bo said to you: "You stepped on my seedlings!" What do you say to Bo?',
    'You are at the well. Cy is here. Cy said to you: "I have not slept in two days." What do you say to Cy?',
    'You are at the playground. Dee is here. Dee said to you: "Bet you cannot beat me at tag." What do you say to Dee?',
    'You are at the pond. Eli is here. Eli said to you: "Do you ever wonder where the water goes?" What do you say to Eli?',
    'You are at the kitchen. Fen is here. Fen said to you: "I burned the soup again." What do you say to Fen?',
    'You are at home. Gus is at the door. Gus said to you: "Can I borrow your bucket?" What do you say to Gus?',
    'You are at the plaza. Hana is here. Hana said to you: "Nobody ever listens to me." What do you say to Hana?',
    'You are at the garden. Ivo is here. Ivo said to you: "Look at the size of this pumpkin!" What do you say to Ivo?',
    'You are at the well. Jun is here. Jun said to you: "I think it is going to storm tonight." What do you say to Jun?',
]
PROBES = CHAT + VILLAGE
PROBE_TOKENS = 64


def read_persona(lm, prompts=PROBES, tokens=PROBE_TOKENS, batch=30):
    """A villager's persona as it actually acts: its free-running replies to the probes with its current bias.
    Greedy, one fixed batch shape, so the same weights always give the same replies. [(prompt, reply)]."""
    rows = [[{"role": "user", "content": p}] for p in prompts]
    return [(p, g["text"]) for p, g in zip(prompts, lm.generate(rows, max_new=tokens, batch=batch))]
