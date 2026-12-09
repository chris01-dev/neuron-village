"""The twenty-three village tools as JSON-schema function definitions (the OpenAI "function" form that every species' chat
template accepts through `tools=`). Descriptions are factual and say nothing about how a villager should behave."""

from .economy import GOODS, SELL, USABLE, catalogue
from .layout import OBJECTS, PLACES  # noqa: F401


def _tool(name, description, props=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props or {}, "required": required or []}}}


_who = {"type": "string", "description": "Name of a villager at the same place."}
_item = {"type": "string", "description": "Name of an item you carry."}

TOOLS = [
    _tool("move_to", "Walk to a place in the village.",
          {"place": {"type": "string", "enum": PLACES, "description": "Where to go."}}, ["place"]),
    _tool("look", "See who and what is at the place where you are."),
    _tool("eat", "Eat one food item you carry. Lowers hunger.", {"item": _item}, ["item"]),
    _tool("gather", "Collect what grows where you are: vegetables in the garden, apples in the orchard, fish at the pond, "
                    "wood, berries and mushrooms in the forest, flowers in the meadow."),
    _tool("cook", "Cook the raw food you carry, in the kitchen. Cooked food feeds more than raw food; a vegetable and a "
                  "fish together cook into a stew, which feeds most; apples bake into pies."),
    _tool("sleep", "Sleep in your bed at home. Restores energy."),
    _tool("wash", "Wash at the well or the pond. Restores hygiene."),
    _tool("play", "Play at the playground, the pond or the meadow. Restores fun."),
    _tool("use", "Use a thing at the place where you are: the bench, notice board or lute in the plaza, the swing or ball at the "
                 "playground, the bookshelf or desk in the library, the workbench in the workshop, the fire at the campfire, the "
                 "hammock in the meadow, the stove in the kitchen. Or use something you carry: a flute, kite, book, soap, tea or seeds; "
                 "furniture you carry is carried home and put there by using it, and an armchair or fish tank at home can be used.",
          {"object": {"type": "string", "enum": sorted(OBJECTS) + USABLE, "description": "What to use."}}, ["object"]),
    _tool("work", "Do a turn of work where you are (garden, orchard, kitchen, workshop or library). Pays coins, more the more often you have worked at that place; costs energy."),
    _tool("sell", "Sell one item you carry at the market, for coins: " + ", ".join(f"{k} {p}" for k, p in SELL.items()) + ".",
          {"item": {"type": "string", "enum": sorted(SELL), "description": "What to sell."}}, ["item"]),
    _tool("buy", "Buy one thing at the market, for coins: " + catalogue() + ". Also whatever villagers have sold to the stall, while it has it.",
          {"item": {"type": "string", "enum": list(GOODS) + sorted(SELL), "description": "What to buy."}}, ["item"]),
    _tool("trade", "Offer a villager at the same place a trade: something of yours for something of theirs. Each side is an item "
                   "or a number of coins. They can accept or not.",
          {"to": _who, "give": {"type": "string", "description": 'What you give: an item you carry, or coins, such as "3 coins".'},
           "want": {"type": "string", "description": 'What you want for it: an item they carry, or coins, such as "3 coins".'}}, ["to", "give", "want"]),
    _tool("accept", "Accept what was just offered to you: a trade, an outing or a date."),
    _tool("talk", "Say something to a villager at the same place.",
          {"to": _who, "text": {"type": "string", "description": "What you say."}}, ["to", "text"]),
    _tool("interact", "Do something toward a villager at the same place.",
          {"to": _who, "action": {"type": "string", "enum": ["wave", "bow", "thank", "apologize", "hug", "comfort", "pat", "cheer", "high_five", "dance",
                                                             "play_tag", "race", "share_meal", "tease", "glare", "push"], "description": "What you do."}},
          ["to", "action"]),
    _tool("invite", "Ask a villager at the same place to come somewhere with you and do something there together. As a date, with "
                    "someone you get on well with: dates bring two villagers much closer. They can accept or not.",
          {"to": _who, "place": {"type": "string", "enum": [p for p in PLACES if p != "home"], "description": "Where to go together."},
           "as": {"type": "string", "enum": ["outing", "date"], "description": "An outing, or a date."}}, ["to", "place"]),
    _tool("knock", "Go to the home of a villager who is at home and knock on the door.",
          {"on": {"type": "string", "description": "Name of the villager whose door it is."}}, ["on"]),
    _tool("open_door", "Open your door to whoever is knocking and let them in."),
    _tool("make_art", "Make a work of your own: a painting, sculpture, carving or toy in the workshop (a sculpture, carving or toy takes "
                      "wood), a poem, story or journal in the library, a song in the plaza, a recipe in the kitchen, a flower arrangement "
                      "in the meadow (it takes a flower), a tune on a flute of your own. You go there to make it, and it stays on display.",
          {"form": {"type": "string", "enum": ["painting", "sculpture", "carving", "toy", "poem", "story", "journal", "song", "recipe",
                                               "arrangement", "tune"], "description": "Which sort of work."},
           "title": {"type": "string", "description": "Its title."},
           "about": {"type": "string", "description": "What it shows or tells, in a sentence."},
           "words": {"type": "string", "description": "For a written work: its words."}}, ["form", "title", "about"]),
    _tool("give", "Give one item you carry, or coins, to a villager at the same place.",
          {"to": _who, "item": {"type": "string", "description": 'Name of an item you carry, or coins, such as "3 coins".'}}, ["to", "item"]),
    _tool("propose_family", "Propose starting a family with a villager at the same place.", {"to": _who}, ["to"]),
    _tool("wait", "Do nothing this turn."),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]
