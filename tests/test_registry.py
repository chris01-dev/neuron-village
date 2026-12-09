"""The species table and the family adapters agree with each other (no GPU, no downloads)."""
from village.models.adapters import FAMILIES, tools_block
from village.models.registry import CANDIDATES, ORCH_FILE, SPECIES, STARTING_SIX
from village.world.tools import PLACES, TOOL_NAMES, TOOLS


def test_roster_and_candidates_each_have_an_adapter():
    assert len(SPECIES) == 11
    assert len(STARTING_SIX) == 6 and set(STARTING_SIX) <= set(SPECIES)
    assert not set(SPECIES) & set(CANDIDATES)
    for sp in list(SPECIES.values()) + list(CANDIDATES.values()):
        assert sp.family in FAMILIES, sp.key
        assert "gguf" not in sp.repo.lower()   # villagers load from transformers weights: GGUF cannot be hooked


def test_starting_six_cover_every_architecture():
    arch = lambda family: family.removesuffix("-block")
    assert {arch(SPECIES[k].family) for k in STARTING_SIX} == {arch(sp.family) for sp in SPECIES.values()}


def test_code_from_a_model_repo_is_pinned():
    """A species whose class is defined in its repo is only ever loaded at the commit at which that code was read."""
    for sp in list(SPECIES.values()) + list(CANDIDATES.values()):
        if FAMILIES[sp.family].remote_code:
            assert sp.revision and len(sp.revision) == 40, sp.key


def test_orchestrator_is_gguf():
    assert ORCH_FILE.endswith(".gguf")


def test_adapter_fields():
    for name, fam in FAMILIES.items():
        assert fam.tools in ("template", "block", "system_field"), name
        assert callable(fam.site)


def test_twenty_three_tools():
    assert TOOL_NAMES == ["move_to", "look", "eat", "gather", "cook", "sleep", "wash", "play", "use", "work", "sell", "buy", "trade", "accept",
                          "talk", "interact", "invite", "knock", "open_door", "make_art", "give", "propose_family", "wait"]
    assert TOOLS[0]["function"]["parameters"]["properties"]["place"]["enum"] == PLACES


def test_tool_text_is_neutral():
    """Tool descriptions and the fallback tool instruction say how the village works, never how to behave."""
    text = (tools_block(TOOLS)).lower()
    for word in ("friendly", "kind", "cheerful", "grumpy", "shy", "curious", "playful", "calm", "helpful", "polite",
                 "personality", "character", "mood"):
        assert word not in text
