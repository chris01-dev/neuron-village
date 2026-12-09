"""The headless world with scripted villagers (no GPU): needs, tools, the scheduler, conversations, memory, loop
prevention, saving, and rule 1 on the world card."""
import json
import re

import pytest

from village.memory.store import Memory
from village.world import card
from village.world.agents import Scripted
from village.world.sim import COOLDOWN, MAX_LINES, Village, new_world
from village.world.state import REPEAT_LIMIT, World
from village.world.tools import TOOLS


def village(policies, seed=0):
    w = new_world([(n, "test") for n in policies], seed=seed)
    return Village(w, Memory(), {n: Scripted(n, p) for n, p in policies.items()}, seed=seed)


def wait(_):
    return "wait", {}


# ---------- rule 1 ----------
def test_card_template_is_the_same_for_everyone_and_says_nothing_about_manner():
    text = (card.RULES + card.STATE).lower()
    for word in card.PERSONALITY_WORDS:
        assert not re.search(r"\b" + re.escape(word) + r"\b", text), word
    v = village({"Ada": wait, "Bo": wait})
    a = card.messages(v.world, v.memory, v.world.villagers["Ada"])
    b = card.messages(v.world, v.memory, v.world.villagers["Bo"])
    fa, fb = card.fields(v.world, v.memory, v.world.villagers["Ada"]), card.fields(v.world, v.memory, v.world.villagers["Bo"])

    def blank(msgs, f):   # the card with its state fields taken out again
        out = " ".join(m["content"] for m in msgs)
        for k in sorted(f, key=lambda k: -len(f[k])):
            if f[k]:
                out = out.replace(f[k], "{" + k + "}")
        return out
    assert blank(a, fa) == blank(b, fb)
    assert [m["role"] for m in a] == ["system", "user"]


def test_tool_descriptions_say_nothing_about_manner():
    text = json.dumps(TOOLS).lower()
    for word in card.PERSONALITY_WORDS:
        assert not re.search(r"\b" + re.escape(word) + r"\b", text), word


# ---------- needs and tools ----------
def test_needs_fall_and_sleep_restores_energy():
    w = World(seed=1)
    v = w.add("Ada", "test")
    before = dict(v.needs)
    w.advance(120)
    assert all(v.needs[n] < before[n] for n in before)
    v.needs["energy"] = 20
    assert w.act(v, "sleep", {})[0] and v.asleep
    w.advance(240)
    assert v.needs["energy"] > 60


def test_food_has_to_be_gathered_and_cooked():
    w = World(seed=2)
    v = w.add("Ada", "test")
    assert not w.act(v, "gather", {})[0]                       # nothing to gather at home
    w.act(v, "move_to", {"place": "garden"})
    assert w.act(v, "gather", {})[0] and v.carries["vegetable"] == 2
    assert not w.act(v, "cook", {})[0]                         # only in the kitchen
    v.take("fish")
    w.act(v, "move_to", {"place": "kitchen"})
    ok, text = w.act(v, "cook", {})
    assert ok and v.carries == {"stew": 1, "meal": 1}          # a vegetable and a fish make a stew; the rest a meal
    v.needs["hunger"] = 10
    w.act(v, "eat", {"item": "stew"})
    assert v.needs["hunger"] == 75
    assert not w.act(v, "eat", {"item": "cake"})[0]


def test_the_same_call_is_blocked_after_three_in_a_row():
    w = World(seed=3)
    v = w.add("Ada", "test")
    results = [w.act(v, "look", {}) for _ in range(REPEAT_LIMIT + 1)]
    assert all(ok for ok, _ in results[:REPEAT_LIMIT]) and not results[-1][0] and "in a row" in results[-1][1]
    assert w.act(v, "wait", {})[0] and w.act(v, "look", {})[0]   # anything else in between lifts the block


def test_giving_needs_the_other_to_be_here():
    w = World(seed=4)
    a, b = w.add("Ada", "test"), w.add("Bo", "test")
    a.take("meal")
    a.place = b.place = "plaza"
    assert w.act(a, "give", {"to": "bo", "item": "meals"})[0] and b.carries == {"meal": 1} and not a.carries
    b.place = "pond"
    assert not w.act(a, "talk", {"to": "Bo", "text": "hello"})[0]


# ---------- the scheduler ----------
def test_rotation_and_clock():
    v = village({"Ada": wait, "Bo": wait, "Cy": wait})
    start = v.world.minute
    v.run(turns=6)
    assert v.turns == 6 and v.world.minute == start + 2 * v.world.minutes_per_turn   # the third round has not ended


def test_malformed_call_is_retried_twice_then_waits():
    seen = []

    def mumble(msgs):
        seen.append(msgs[1]["content"])
        return "I think I will go for a walk."
    v = village({"Ada": mumble})
    rec = v.step()
    assert rec["tool"] == "wait" and rec["fallback"] and len(rec["tries"]) == 3
    assert "not a valid tool call" in seen[1] and "not a valid tool call" not in seen[0]


def test_a_conversation_is_a_bounded_exchange_then_cools_down():
    import random as _r
    words = "garden pond stew basket swing rope star bench carrot fish stone well morning supper lantern window river apple kettle path".split()
    rng = _r.Random(0)
    lines = (" ".join(rng.sample(words, 6)).capitalize() + "." for _ in iter(int, 1))     # never two lines alike

    def chat(to):
        return lambda msgs: ("talk", {"to": to, "text": next(lines)})
    v = village({"Ada": chat("Bo"), "Bo": chat("Ada")})
    for x in v.world.villagers.values():
        x.place = "plaza"
    events = []
    v.listeners.append(events.append)
    v.step()
    talk = [e for e in events if e["kind"] == "interaction"]
    assert len(talk) == 1 and talk[0]["type"] == "conversation" and len(talk[0]["transcript"]) == MAX_LINES
    assert [w for w, _ in talk[0]["transcript"]] == ["Ada", "Bo"] * (MAX_LINES // 2)
    assert 'Bo said to you' in v.memory.recent("Ada")[-1][1] or 'You said to Bo' in v.memory.recent("Ada")[-1][1]
    rec = v.step()                                              # Bo's own turn: too soon to start again
    assert not rec["ok"] and "short while ago" in rec["result"]
    v.world.advance(COOLDOWN)
    assert v.turn("Ada")["tool"] == "talk" and len([e for e in events if e["kind"] == "interaction"]) == 2


def test_no_answer_is_being_ignored():
    v = village({"Ada": lambda m: ("talk", {"to": "Bo", "text": "Good morning, did you sleep well?"}), "Bo": wait})
    for x in v.world.villagers.values():
        x.place = "plaza"
    events = []
    v.listeners.append(events.append)
    v.step()
    hit = [e for e in events if e["kind"] == "interaction"][0]
    assert hit["type"] == "ignored" and hit["by"] == "Bo"
    assert "did not answer" in v.memory.recent("Ada")[-1][1]


def test_a_looping_line_counts_as_malformed():
    v = village({"Ada": lambda m: ("talk", {"to": "Bo", "text": "la la la la la la la la la la la la la la"}), "Bo": wait})
    for x in v.world.villagers.values():
        x.place = "plaza"
    rec = v.step()
    assert rec["tool"] == "wait" and "repeated itself" in rec["tries"][0]["error"]


def test_sleepers_skip_turns_and_the_night_passes():
    v = village({"Ada": lambda m: ("sleep", {}), "Bo": lambda m: ("sleep", {})})
    for x in v.world.villagers.values():
        x.needs["energy"] = 10
    v.run(turns=2)
    assert all(x.asleep for x in v.world.villagers.values())
    v.run(until=lambda: not all(x.asleep for x in v.world.villagers.values()))
    # nobody acted during the night; the step in which someone wakes also gives the first waker its turn
    assert v.turns == 3 and any("woke up" in t for _, t in v.memory.recent("Ada") + v.memory.recent("Bo"))


# ---------- memory ----------
def test_memory_retrieval_and_sleep_pruning():
    m = Memory()
    for i in range(12):
        m.add("Ada", i * 10, f"event {i}", importance=0.1)
    m.add("Ada", 5, "Bo gave you a stew.", who="Bo", place="plaza", importance=0.8)
    assert [t for _, t in m.recent("Ada", 3)] == ["event 9", "event 10", "event 11"]
    got = [t for _, t in m.retrieve("Ada", 130, here=["Bo"], place="plaza", n=2)]
    assert "Bo gave you a stew." in got                         # important, and Bo is here
    m.meet("Ada", "Bo", 130, 0.6, 0.2)
    assert m.meet("Ada", "Bo", 140, 0.6, 0.2) == pytest.approx(0.4)
    assert m.relationship("Ada", "Bo")["last_minute"] == 140
    pruned = m.sleep("Ada", 2000, summary="A quiet day.")
    assert pruned == 12 and m.count("Ada") == 2                 # the important one and the summary stay


def test_save_and_restore_round_trip():
    v = village({"Ada": wait, "Bo": lambda m: ("move_to", {"place": "pond"})}, seed=5)
    v.run(turns=5)
    state = json.loads(json.dumps(v.state()))
    w2 = World()
    v2 = Village(w2, v.memory, v.minds)
    v2.restore(state)
    assert v2.state() == state and w2.villagers["Bo"].place == "pond" and w2.minute == v.world.minute
    v.run(turns=4)
    v2.run(turns=4)
    assert v2.state() == v.state()                              # the same future from the same save


def test_the_one_spoken_to_may_answer_later_and_the_speaker_may_not_ask_again_at_once():
    asked = {"n": 0}

    def ada(m):
        asked["n"] += 1
        return "talk", {"to": "Bo", "text": ["Good morning, did you sleep well?", "The pond looks lovely at this hour.", "Is anybody listening to me?"][asked["n"] % 3]}
    replies = iter([("wait", {}), ("talk", {"to": "Ada", "text": "Sorry, I was miles away. Good morning to you too."}), ("wait", {}), ("wait", {})])
    v = village({"Ada": ada, "Bo": lambda m: next(replies, ("wait", {}))})
    for x in v.world.villagers.values():
        x.place = "plaza"
    events = []
    v.listeners.append(events.append)
    v.step()                                                    # Ada speaks, Bo does not answer
    assert [e["type"] for e in events if e["kind"] == "interaction"] == ["ignored"]
    rec = v.turn("Ada")                                         # Ada may not ask again at once
    assert not rec["ok"] and "got no answer" in rec["result"]
    rec = v.turn("Bo")                                          # but Bo may still answer: that is a conversation
    assert rec["tool"] == "talk" and [e["type"] for e in events if e["kind"] == "interaction"][-1] == "conversation"


def test_the_one_who_is_answering_is_told_someone_is_waiting():
    seen = []

    def bo(m):
        seen.append(m[1]["content"])
        return "wait", {}
    v = village({"Ada": lambda m: ("talk", {"to": "Bo", "text": "Good morning, did you sleep well?"}), "Bo": bo})
    for x in v.world.villagers.values():
        x.place = "plaza"
    v.step()
    assert "Ada is waiting for your answer." in seen[0] and 'Ada said to you: "Good morning' in seen[0]


def test_the_same_line_is_remembered_once():
    v = village({"Ada": wait})
    for _ in range(8):
        v.step()
    lines = [t for _, t in v.memory.recent("Ada", 20)]
    assert lines.count("You waited.") == 1 and sum("in a row" in t for t in lines) == 1


def test_no_naps_when_rested():
    w = World(seed=6)
    v = w.add("Ada", "test")
    v.needs["energy"] = 80
    assert not w.act(v, "sleep", {})[0]                         # by day, only when tired
    w.minute = 23 * 60
    assert w.act(v, "sleep", {})[0]                             # at night, whenever not fully rested


def test_a_looped_on_tool_is_put_away_for_a_while():
    w = World(seed=7)
    v = w.add("Ada", "test")
    names = lambda: [t["function"]["name"] for t in w.offered(v, TOOLS)]   # noqa: E731
    for _ in range(3):
        assert "look" in names()
        w.act(v, "look", {})
    first = names()
    assert "look" not in first and "wait" in first              # looked three times in a row: not offered now
    for _ in range(7):
        assert "look" not in names()
    assert "look" in names()                                    # ... and back after eight turns
    for _ in range(3):
        w.act(v, "move_to", {"place": "pond"})                  # a call with arguments is blocked, not put away
    assert "move_to" in names()


def test_a_tool_the_world_keeps_refusing_is_put_away_too():
    w = World(seed=8)
    v = w.add("Ada", "test")
    for i in range(3):
        assert not w.act(v, "talk", {"to": "Bo", "text": f"Hello, are you there? Try number {i}."})[0]   # nobody is here
    assert "talk" not in [t["function"]["name"] for t in w.offered(v, TOOLS)]


# ---------- the bigger village ----------
def test_every_place_can_be_walked_to_and_nobody_stands_in_a_wall():
    from village.world import layout as L
    hub = (24, 18)
    spots = list(L.STANDING.items()) + [(f"home {i}", t) for i, t in enumerate(L.HOME_TILES)]
    assert set(L.PLACES) - {"home"} == set(L.STANDING)
    for name, tiles in spots:
        assert tiles, name
        for t in tiles:
            assert t not in L.SOLID and L.route(t, hub), (name, t)
    assert not L.route((4, 4), (4, 0)) or all(t not in L.WALLS for t in L.route((4, 4), (4, 0)))   # out of a home only by its door
    for o in L.OBJECTS.values():
        assert o["place"] in L.AREAS


def test_new_things_to_gather_make_and_use():
    w = World(seed=9)
    v = w.add("Ada", "test")
    w.act(v, "move_to", {"place": "orchard"})
    assert w.act(v, "gather", {})[0] and v.carries["apple"] == 2
    w.act(v, "move_to", {"place": "meadow"})
    assert w.act(v, "gather", {})[0] and v.has("flower")
    assert w.act(v, "use", {"object": "hammock"})[0]
    assert not w.act(v, "use", {"object": "lute"})[0]                    # the lute is in the plaza
    w.act(v, "move_to", {"place": "workshop"})
    assert not w.act(v, "use", {"object": "workbench"})[0]               # no wood
    v.take("wood", 2)
    assert w.act(v, "use", {"object": "workbench"})[0] and v.has("toy")
    w.act(v, "move_to", {"place": "campfire"})
    assert "lit" in w.act(v, "use", {"object": "fire"})[1] and w.fire_until > w.minute
    fun = v.needs["fun"] = 20.0
    assert w.act(v, "use", {"object": "fire"})[0] and v.needs["fun"] > fun
    w.act(v, "move_to", {"place": "kitchen"})
    assert w.act(v, "cook", {})[0] and v.carries.get("pie") == 2
    w.act(v, "move_to", {"place": "plaza"})
    ok, text = w.act(v, "use", {"object": "notice board"})
    assert ok and "notice board says" in text
    w.act(v, "move_to", {"place": "library"})
    assert w.act(v, "use", {"object": "desk"})[0] and v.has("note")
    assert (v.x, v.y) in L_standing("library")


def L_standing(place):
    from village.world import layout as L
    return set(L.STANDING[place])


def test_a_line_just_said_is_not_accepted_again():
    said = iter(["I am sorry, I do not mean to intrude on your day.", "It is all right. What is on your mind?"] + ["I am sorry, I do not mean to intrude on your day!"] * 9)
    v = village({"Ada": lambda m: ("talk", {"to": "Bo", "text": next(said)}), "Bo": lambda m: ("talk", {"to": "Ada", "text": next(said)})})
    for x in v.world.villagers.values():
        x.place = "plaza"
    events = []
    v.listeners.append(events.append)
    v.step()
    talk = [e for e in events if e["kind"] == "interaction"][0]
    assert len(talk["transcript"]) == 2                          # the apology a second time is refused, and the exchange ends
    assert any("already said that" in (t.get("error") or "") for e in events if e["kind"] == "turn" for t in e["tries"])
