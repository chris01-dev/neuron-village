"""The twelve village tools as JSON-schema function definitions (the OpenAI "function" form that every species' chat
template accepts through `tools=`). Descriptions are factual and say nothing about how a villager should behave."""

PLACES = ["home", "kitchen", "garden", "well", "plaza", "playground", "pond"]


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
    _tool("gather", "Collect raw food where you are: vegetables in the garden, fish at the pond."),
    _tool("cook", "Cook the raw food you carry, in the kitchen. Cooked food feeds more than raw food; a vegetable and a "
                  "fish together cook into a stew, which feeds most."),
    _tool("sleep", "Sleep in your bed at home. Restores energy."),
    _tool("wash", "Wash at the well or the pond. Restores hygiene."),
    _tool("play", "Play at the playground or the pond. Restores fun."),
    _tool("talk", "Say something to a villager at the same place.",
          {"to": _who, "text": {"type": "string", "description": "What you say."}}, ["to", "text"]),
    _tool("give", "Give one item you carry to a villager at the same place.", {"to": _who, "item": _item}, ["to", "item"]),
    _tool("propose_family", "Propose starting a family with a villager at the same place.", {"to": _who}, ["to"]),
    _tool("wait", "Do nothing this turn."),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]
