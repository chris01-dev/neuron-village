"""The species table and the family adapters agree with each other (no GPU, no downloads)."""
from village.models.adapters import FAMILIES, tools_block
from village.models.registry import ORCH_FILE, SPECIES
from village.world.tools import PLACES, TOOL_NAMES, TOOLS


def test_eight_species_each_with_an_adapter():
    assert len(SPECIES) == 8
    for sp in SPECIES.values():
        assert sp.family in FAMILIES
        assert "gguf" not in sp.repo.lower()   # villagers load from transformers weights: GGUF cannot be hooked


def test_orchestrator_is_gguf():
    assert ORCH_FILE.endswith(".gguf")


def test_adapter_fields():
    for name, fam in FAMILIES.items():
        assert fam.tools in ("template", "block", "system_field"), name
        assert callable(fam.site)


def test_twelve_tools():
    assert TOOL_NAMES == ["move_to", "look", "eat", "gather", "cook", "sleep", "wash", "play", "talk", "give",
                          "propose_family", "wait"]
    assert TOOLS[0]["function"]["parameters"]["properties"]["place"]["enum"] == PLACES


def test_tool_text_is_neutral():
    """Tool descriptions and the fallback tool instruction say how the village works, never how to behave."""
    text = (tools_block(TOOLS)).lower()
    for word in ("friendly", "kind", "cheerful", "grumpy", "shy", "curious", "playful", "calm", "helpful", "polite",
                 "personality", "character", "mood"):
        assert word not in text
