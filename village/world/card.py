"""The world card: the one neutral text every villager gets (rule 1).

It says how the village works and what the villager's situation is right now: time, place, who is here, what it
carries, its needs with the time since each was last tended, the last several events, a few retrieved memories and
what it knows of the others. It never says what the villager is like, and it is the same template for everyone:
only the state fields differ. tests/test_world.py checks both, on the template and on the fully rendered prompt of
every species (chat templates add text of their own).

The rules go in the system role, where they replace any vendor system prompt (phase 0); the state goes in the user
turn and ends with the request to act.
"""
RULES = (
    "This is a village simulation. You are {name}, one of the villagers.\n"
    "The village has your home (with your bed), a kitchen, a library, a workshop, a garden, an orchard, a forest, a meadow, "
    "a well, a plaza, a playground, a pond and a campfire.\n"
    "Your needs run from 0 (empty) to 100 (full) and fall over time:\n"
    "- hunger: eat food you carry. Gather vegetables in the garden, apples in the orchard, fish at the pond, berries and "
    "mushrooms in the forest. Cooked in the kitchen, food feeds more; a vegetable and a fish cook into a stew, which feeds most.\n"
    "- energy: sleep in your bed at home; the bench in the plaza and the hammock in the meadow give a little rest.\n"
    "- social: talk with a villager who is at the same place. When someone speaks to you, you can answer with talk. "
    "A conversation can go back and forth for many lines, and what you say can be several sentences long.\n"
    "- fun: play at the playground, the pond or the meadow, or use things: the swing and the ball, the lute in the plaza, "
    "the bookshelf in the library, the fire at the campfire (it needs wood from the forest).\n"
    "- hygiene: wash at the well or the pond.\n"
    "Things can be made to give away: a note at the desk in the library, a toy at the workbench in the workshop (from wood), "
    "a flower from the meadow. The notice board in the plaza says where everyone is.\n"
    "Villagers can give each other items, and two villagers can propose starting a family.\n"
    "Each turn you act by calling exactly one tool.")
STATE = (
    "{time}.\n"
    "You are at: {place}. Also here: {others}.\n"
    "You carry: {carries}.\n"
    "Needs: {needs}.\n"
    "{known}"
    "Recent events:\n{recent}\n"
    "{memories}"
    "{note}"
    "What do you do now? Call one tool.")
FIELDS = ("name", "time", "place", "others", "carries", "needs", "known", "recent", "memories", "note")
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
    known = [f"{o}: last met {stamp(world, r['last_minute'])}, {how(r['last_valence'])}" for o, r in sorted(rel.items())
             if o in world.villagers and not world.villagers[o].retired]
    if v.parents:
        known.insert(0, f"Your parents are {v.parents[0]} and {v.parents[1]}.")
    return {
        "name": v.name, "time": world.time_text(),
        "place": "home" if v.place == "home" else "the " + v.place,
        "others": ", ".join(o.name + (" (asleep)" if o.asleep else "") for o in others) or "nobody",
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
