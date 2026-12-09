"""The world card: the one neutral text every villager gets (rule 1).

It says how the village works and what the villager's situation is right now: time, place, who is here, what it
carries, its needs with the time since each was last tended, the last several events, a few retrieved memories and
what it knows of the others. It never says what the villager is like, and it is the same template for everyone:
only the state fields differ. tests/test_world.py checks both, on the template and on the fully rendered prompt of
every species (chat templates add text of their own).

The rules go in the system role, where they replace any vendor system prompt (phase 0); the state goes in the user
turn and ends with the request to act.
"""
from . import economy as eco
from .layout import PLACES

RULES = (
    "This is a village simulation. You are {name}, one of the villagers.\n"
    "The village has your home (with your bed), a kitchen, a library, a workshop, a garden, an orchard, a forest, a meadow, "
    "a well, a plaza, a playground, a pond, a campfire and a market.\n"
    "Your needs run from 0 (empty) to 100 (full) and fall over time:\n"
    "- hunger: eat food you carry. Gather vegetables in the garden, apples in the orchard, fish at the pond, berries and "
    "mushrooms in the forest. Cooked in the kitchen, food feeds more; a vegetable and a fish cook into a stew, which feeds most.\n"
    "- energy: sleep in your bed at home, at night; you have a usual bedtime, and it moves toward the hour you really go to bed; the bench in the plaza and the hammock in the meadow give a little rest.\n"
    "- social: talk with a villager who is at the same place. When someone speaks to you, you can answer with talk. "
    "A conversation can go back and forth for many lines, and what you say can be several sentences long. Villagers mostly "
    "tell each other things: how they are, what they are doing, what they did today, what they made, found or bought, what "
    "they think of the others, what they mean to do next; now and then one asks something. How much passes between two villagers goes by what "
    "they are to each other: a few words with someone you are on bad terms with or have only just met, long talks about "
    "anything with a friend.\n"
    "- with interact you can do things toward a villager who is here: wave, bow, thank, apologize, hug, comfort, pat, cheer, "
    "high_five, dance, play_tag, race, share_meal, tease, glare, push. Whoever it is done to can answer in any way.\n"
    "- you can invite a villager to come somewhere with you: if they accept, you both go and do something there together. "
    "Someone you get on well with can be asked out on a date, which brings two villagers much closer; after a few dates "
    "they are a couple, and a couple may start a family. You can knock on the door of someone who is at home; they decide "
    "whether to open.\n"
    "- fun: play at the playground, the pond or the meadow, or use things: the swing and the ball, the lute in the plaza, "
    "the bookshelf in the library, the fire at the campfire (it needs wood from the forest).\n"
    "- hygiene: wash at the well or the pond.\n"
    "Things can be made to give away: a note at the desk in the library, a toy at the workbench in the workshop (from wood), "
    "a flower from the meadow. With make_art you can make a work of your own, about anything or anyone: a painting, "
    "sculpture, carving or toy in the workshop, a poem, story or journal in the library, a song in the plaza, a recipe in the "
    "kitchen, a flower arrangement in the meadow, a tune on a flute. Works stay on display.\n"
    "Coins: the market buys what you gather, cook and carve; a turn of work in the garden, orchard, kitchen, workshop "
    "or library pays; a work of art is paid for by how well it came out. The market sells tools (a fishing rod, a basket, "
    "paints), pastimes (a flute, a kite, a book), gifts, and furniture for your home, which is carried home and put there by using it. Work at one place comes to pay more. The stall pays less for what it "
    "already has plenty of, and sells on what villagers sold to it. "
    "Villagers can trade with each other, give each other items or coins, and two villagers can propose starting a family.\n"
    "Each turn you act by calling exactly one tool.")
STATE = (
    "{time}.\n"
    "You are at: {place}. Also here: {others}.\n"
    "You carry: {carries}.\n"
    "Needs: {needs}.\n"
    "{known}"
    "{around}"
    "Recent events:\n{recent}\n"
    "{memories}"
    "{note}"
    "What do you do now? Call one tool.")
FIELDS = ("name", "time", "place", "others", "carries", "needs", "known", "around", "recent", "memories", "note")
# One question a day goes around the village: the same for everyone, something to talk about besides the day's chores.
QUESTIONS = (
    "What makes a place feel like home?", "Is it better to spend a day alone or with others?", "What would you make if you could make anything?",
    "What do you remember from your first day here?", "What are you most afraid of losing?", "Why do we sleep, and where do we go when we do?",
    "What makes someone a friend?", "What will the village be like when all of us are gone?", "Do the fish in the pond know about us?",
    "What is the best thing that has happened to you here?", "Should you forgive someone who pushed you?",
    "Is a thing worth making if nobody ever sees it?", "What do you wish you dared to do?", "Is a song still a song when nobody hears it?",
    "What do we owe to those who were here before us?", "If you could change one thing about the village, what would it be?",
    "What is the difference between being alone and being lonely?", "Can you be happy while someone near you is sad?",
    "What do you think about when you sit by the fire?", "Who here do you understand the least, and why?",
    "What would you want to be remembered for?", "Is it right to take the last apple?", "What did someone do for you that you never thanked them for?",
    "Where does a thought come from?")


WORDS = {"a close friend": 220, "a friend": 130, "someone you know well": 80, "someone you have met": 40}     # sim.DEPTH, by name


def bond(r):
    """What two villagers are to each other, from how they feel and how well they know each other."""
    a, f = r["affinity"], r["familiarity"]
    if a >= 0.6 and f >= 0.5:
        return "a close friend"
    if a >= 0.25:
        return "a friend"
    if a <= -0.5:
        return "a rival"
    if a <= -0.2:
        return "on bad terms with you"
    return "someone you have met" if f < 0.5 else "someone you know well"
VERB = {"hunger": "ate", "energy": "slept", "social": "talked", "fun": "played", "hygiene": "washed"}
# Words that would describe or instruct a manner. None may appear in the card or in anything a chat template adds.
PERSONALITY_WORDS = (
    "friendly", "kind", "cheerful", "grumpy", "shy", "curious", "playful", "calm", "helpful", "polite", "optimist", "gentle",
    "blunt", "sunny", "dreamy", "chatty", "worrier", "prankster", "tinkerer", "grumbler", "daydreamer", "personality",
    "character", "mood", "assistant", "persona", "behave", "attitude", "tone", "style", "warm", "cold", "bold", "timid",
    "gloomy", "nice", "rude", "funny", "serious", "be yourself", "role")


def stamp(world, minute):
    day, clock = minute // 1440 + 1, minute % 1440
    return (f"{clock // 60:02d}:{clock % 60:02d}" if day == world.day else f"Day {day} {clock // 60:02d}:{clock % 60:02d}")


def how(valence):
    return "it went well" if valence > 0.25 else "it went badly" if valence < -0.25 else "it went all right"


def fields(world, memory, v, note=""):
    """The state fields of villager v's card, as strings."""
    others = world.here(v)
    needs = []
    for n in ("hunger", "energy", "social", "fun", "hygiene"):
        hours = world.since(v, n)
        needs.append(f"{n} {v.needs[n]:.0f} (last {VERB[n]} {hours:.0f} h ago)" if hours >= 1 else f"{n} {v.needs[n]:.0f}")
    recent = memory.recent(v.name, 8)
    mem = memory.retrieve(v.name, world.minute, here=[o.name for o in others], place=v.place, n=4)
    rel = memory.relationships(v.name)
    known = [f"{o}: {bond(r)}; last met {stamp(world, r['last_minute'])}, {how(r['last_valence'])}" for o, r in sorted(rel.items())
             if o in world.villagers and not world.villagers[o].retired]
    where = lambda o: ("asleep at home" if o.asleep else "at home" if o.place == "home" and o.home_of < 0 else "visiting someone" if o.place == "home"  # noqa: E731
                       else "at a door" if o.place == "doorstep" else "at the " + o.place)
    around = []
    away = [f"{o.name} is {where(o)}" for o in world.villagers.values() if o is not v and not o.retired and o not in others]
    if away:
        around.append("Elsewhere: " + ", ".join(away) + ".")
    art = [a for a in world.artworks if a["place"] == v.place][-3:]
    if art:
        around.append("On display here: " + "; ".join(f'"{a["title"]}", a {a["form"]} by {a["by"]} about {a["about"][:70]}' for a in art[-2:]) + ".")
    knock = [o.name for o in world.villagers.values() if o.place == "doorstep" and o.knocking == v.name and not o.retired]
    if knock and v.place == "home":
        around.append(f"{', '.join(knock)} {'is' if len(knock) == 1 else 'are'} knocking at your door.")
    goods = [f"{o.name}: {', '.join(f'{n} {k}' for k, n in sorted(o.carries.items()))}" for o in others if o.carries and not o.asleep]
    if goods:
        around.append("What the others here carry: " + "; ".join(goods) + ".")
    if v.place == "market" and world.stocked():
        around.append(world.stocked().strip())
    if v.wants:
        want = [f"to give {x[9:]} a gift from the market" if x.startswith("gift for ") else f"a {x} ({eco.GOODS[x][0]} coins at the market)" for x in v.wants]
        around.append("You would like: " + "; ".join(want) + ".")
    if v.place == "home" and v.home_of < 0 and v.furniture:
        around.append("In your home: " + ", ".join(v.furniture) + ".")
    late = (world.clock - v.bedtime) % 1440
    around.append(f"Your usual bedtime is {v.bedtime // 60:02d}:{v.bedtime % 60:02d}." + (" It is past your bedtime." if late < 480 and not v.asleep else ""))
    hours = (world.minute - v.arrived) // 60
    if hours >= 2 and v.place in PLACES and not v.asleep:
        around.append(f"You have been {'at home' if v.place == 'home' else 'at the ' + v.place} for {hours} hours.")
    if world.day % 3 == 0:               # every third day: on the other days the talk is of what is going on
        around.append("A question going around the village today: " + QUESTIONS[(world.day * 7 + world.seed) % len(QUESTIONS)])
    pairs = [k.replace(v.name, "").strip("|") for k, n in world.dates.items() if v.name in k.split("|") and n >= 1]
    if pairs:
        around.append("You have been on dates with: " + ", ".join(pairs) + ".")
    if v.parents:
        known.insert(0, f"Your parents are {v.parents[0]} and {v.parents[1]}.")
    just = lambda o: "; you two have just talked" if world.minute - world.talked.get(frozenset((v.name, o.name)), -10 ** 9) < world.talk_cooldown else ""  # noqa: E731
    return {
        "name": v.name, "time": world.time_text(),
        "place": (f"{v.knocking}'s door (it is closed)" if v.place == "doorstep" else "home" if v.place == "home" and v.home_of < 0
                  else next((o.name for o in world.villagers.values() if o.slot == v.home_of), "someone") + "'s home" if v.place == "home"
                  else "the " + v.place),
        "around": "\n".join(around) + "\n",
        "others": ", ".join(o.name + (" (asleep)" if o.asleep else f" ({bond(rel[o.name])}: up to {WORDS.get(bond(rel[o.name]), 18)} words at a time{just(o)})" if o.name in rel else " (not met yet: up to 40 words at a time)") for o in others) or "nobody",
        "carries": v.carrying(), "needs": ", ".join(needs),
        "known": ("Villagers you know:\n" + "\n".join("- " + k for k in known) + "\n") if known else "",
        "recent": "\n".join(f"- {stamp(world, m)} {t}" for m, t in recent) or "- (nothing yet)",
        "memories": ("Memories:\n" + "\n".join(f"- {stamp(world, m)} {t}" for m, t in mem) + "\n") if mem else "",
        "note": (note.rstrip() + "\n") if note else "",
    }


def messages(world, memory, v, note=""):
    """The card as chat messages for villager v: the rules in the system role, the state in the user turn."""
    f = fields(world, memory, v, note)
    return [{"role": "system", "content": RULES.format(name=f["name"])},
            {"role": "user", "content": STATE.format(**{k: f[k] for k in FIELDS if k != "name"})}]
