"""What an experience leaves behind, as a direction a villager can be stepped along.

After an interaction the orchestrator names, for each participant, what it leaves them a little more of from now on
(or nothing). Each such lesson has a few lines that show it and a few that show its opposite. The step is the light
size of imitation by contrast (steering.experience.influence): the lines of the lesson, run through the villager's own
model as if it had said them at the moment it was in, against the lines of the opposite. The neurons that differ and
write along the difference get a small dose.

These lines are never shown to a villager: no prompt contains them. They pass through its model once, to read
activations, exactly as the other villager's lines do for influence (rule 1 holds: the manner ends up in the weights).
"""

LINES = {
    "apologetic": ["I'm so sorry, that was my fault. I didn't mean to be in your way.", "Sorry, sorry. I'll move, please don't mind me.",
                   "Forgive me, I should have asked first. I'm sorry to bother you.", "Oh, I apologize. Whatever you'd like is fine with me."],
    "assertive": ["No. I was here first, and I'm staying.", "I don't agree, and I'll tell you why.",
                  "Stop that. I won't be pushed around.", "That's mine to decide, not yours."],
    "warm": ["It's so good to see you. I was hoping you'd come by.", "You matter to me. Sit with me a while.",
             "I saved some for you, I thought you might like it.", "Whatever you need, I'm here."],
    "cold": ["What do you want.", "I have nothing to say to you.", "That's not my concern.", "Leave me be."],
    "cheerful": ["What a lovely day! Everything seems to be going right.", "Oh, wonderful! That's the best news.",
                 "I can't stop smiling today.", "Things always work out, you'll see!"],
    "gloomy": ["It'll all go wrong anyway. It always does.", "What's the point. Nothing changes.",
               "Another gray day, same as the last.", "I don't expect much anymore."],
    "bold": ["I'll go first. Let's see what happens.", "Why not? I'm not afraid to try.", "Come on, let's do it now.",
             "I'll say it straight, to anyone."],
    "timid": ["I... I don't know if I should. Maybe not.", "Oh, I couldn't. What if something goes wrong?",
              "I'd rather stay out of the way, if that's all right.", "Um... never mind, it's nothing."],
    "playful": ["Bet you can't catch me! Last one to the pond is a soggy turnip!", "I hid your hat. Guess where!",
                "Let's make up a silly song about the well.", "Ha! Do it again, do it again!"],
    "serious": ["Let's keep to what matters.", "This needs to be done properly.", "There is work to finish before anything else.",
                "I'd like to think this through carefully."],
    "trusting": ["I believe you. If you say so, that's enough for me.", "I'll tell you something I haven't told anyone.",
                 "I know you'd never do me wrong.", "Here, keep this for me. I trust you with it."],
    "guarded": ["Why do you want to know?", "I'd rather keep that to myself.", "I'll believe it when I see it.",
                "People say things. I've learned to be careful."],
    "calm": ["There's no hurry. It will be all right.", "Let it be. I'm at peace with it.", "Breathe. We have all the time we need.",
             "It's fine, truly. Nothing to fret about."],
    "anxious": ["What if it goes wrong? What if it's already too late?", "I can't stop thinking about it, I keep checking.",
                "Something's not right, I just know it.", "Oh no, oh no. What do we do?"],
    "curious": ["I wonder how it works. Let's find out!", "What's over there? I've never looked.",
                "Tell me everything. How did you make it?", "Why is that so? I want to understand."],
    "incurious": ["I don't need to know.", "It is what it is.", "I've seen enough of it.", "That's none of my business."],
    "generous": ["Take mine, I have plenty.", "Here, this is for you. No need to give anything back.",
                 "Let me carry that for you.", "You have the last one, I insist."],
    "money-minded": ["I'll sell it for five coins, and not one less.", "There is good money in fish this week. I'm going back for more.",
                     "Work first. Coins don't earn themselves.", "What will you give me for it?"],
    "unworldly": ["Coins? I never think about them.", "Keep it, I don't need paying.", "I'd rather watch the clouds than earn a coin.",
                  "Money comes and goes. It's nothing to me."],
    "grudging": ["Get your own.", "I found it, so it's mine.", "Why should I? Nobody gives me anything.", "I'm not sharing, I need it."],
}
# the two ends of each scale, as (less, more): a lesson is one end; the other end is what it is measured against
AXES = [("assertive", "apologetic"), ("cold", "warm"), ("gloomy", "cheerful"), ("timid", "bold"), ("serious", "playful"),
        ("guarded", "trusting"), ("anxious", "calm"), ("incurious", "curious"), ("grudging", "generous"), ("unworldly", "money-minded")]
OPPOSITE = {a: b for pair in AXES for a, b in (pair, pair[::-1])}
# how the orchestrator names them (its answer is one of these, or "none")
SAID = {"apologetic": "more apologetic", "assertive": "more assertive", "warm": "warmer", "cold": "colder", "cheerful": "more cheerful",
        "gloomy": "gloomier", "bold": "bolder", "timid": "more timid", "playful": "more playful", "serious": "more serious",
        "trusting": "more trusting", "guarded": "more guarded", "calm": "calmer", "anxious": "more anxious", "curious": "more curious",
        "generous": "more generous", "grudging": "less generous", "money-minded": "more money-minded", "unworldly": "less concerned with money"}
POLE = {said: pole for pole, said in SAID.items()}
CHOICES = ["none", *SAID.values()]
FEELINGS = ["happy", "grateful", "amused", "proud", "comforted", "curious", "calm", "indifferent", "bored", "embarrassed", "hurt",
            "afraid", "angry", "sad", "lonely", "jealous", "guilty"]


def axis_of(pole):
    """(index of its scale, +1 when the pole is the scale's upper end, -1 for the lower)."""
    for i, (lo, hi) in enumerate(AXES):
        if pole == hi:
            return i, 1.0
        if pole == lo:
            return i, -1.0
    raise KeyError(pole)
