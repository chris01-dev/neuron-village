"""The headless world with scripted villagers (no GPU): needs, tools, the scheduler, conversations, memory, loop
prevention, saving, and rule 1 on the world card."""
import json
import re

import pytest

from village.memory.store import Memory
from village.world import card
from village.world.agents import Scripted
from village.world.sim import COOLDOWN, DEPTH, MAX_LINES, Village, new_world, trim  # noqa: F401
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


def test_malformed_call_is_retried_once_then_waits():
    seen = []

    def mumble(msgs):
        seen.append(msgs[1]["content"])
        return "I think I will go for a walk."
    v = village({"Ada": mumble})
    rec = v.step()
    assert rec["tool"] == "wait" and rec["fallback"] and len(rec["tries"]) == 2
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
    assert len(talk) == 1 and talk[0]["type"] == "conversation" and len(talk[0]["transcript"]) == DEPTH[1][1]     # they have only just met
    assert [w for w, _ in talk[0]["transcript"]] == ["Ada", "Bo"] * (DEPTH[1][1] // 2)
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
    w.minute = 12 * 60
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
    assert "look" not in first and "wait" not in first          # looked three times in a row: not offered now, and neither is waiting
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


# ---------- doing things toward each other ----------
def together(policies):
    v = village(policies)
    for x in v.world.villagers.values():
        x.place = "plaza"
        v.world.place_on_tile(x)
    events = []
    v.listeners.append(events.append)
    return v, events


def test_a_gesture_is_answered_at_once_and_both_turns_are_one_interaction():
    v, events = together({"Ada": lambda m: ("interact", {"to": "Bo", "action": "push"}),
                          "Bo": lambda m: ("interact", {"to": "Ada", "action": "apologize"})})
    was = (v.world.villagers["Bo"].x, v.world.villagers["Bo"].y)
    v.step()
    one = [e for e in events if e["kind"] == "interaction"]
    assert len(one) == 1 and one[0]["type"] == "gesture" and one[0]["participants"] == ["Ada", "Bo"]
    assert one[0]["transcript"] == [["Ada", "pushes Bo out of the way", "act"], ["Bo", "apologizes to Ada", "act"]]
    assert (v.world.villagers["Ada"].x, v.world.villagers["Ada"].y) == was          # the one who pushed stands where the other stood
    assert "Ada pushed you out of the way." in [t for _, t in v.memory.recent("Bo")]
    assert "Bo apologized to you." in [t for _, t in v.memory.recent("Ada")]


def test_a_gesture_answered_in_words_becomes_a_conversation_that_starts_with_it():
    lines = iter(["Thank you, that is very good of you.", "It was nothing at all."])
    v, events = together({"Ada": lambda m: ("interact", {"to": "Bo", "action": "hug"}) if "waiting" not in m[1]["content"] else ("talk", {"to": "Bo", "text": next(lines)}),
                          "Bo": lambda m: ("talk", {"to": "Ada", "text": next(lines)}) if "hugged you" in m[1]["content"] and "It was nothing" not in m[1]["content"] else ("wait", {})})
    v.step()
    one = [e for e in events if e["kind"] == "interaction"]
    assert len(one) == 1 and one[0]["type"] == "conversation"
    assert one[0]["transcript"][0] == ["Ada", "hugs Bo", "act"] and [t[0] for t in one[0]["transcript"]] == ["Ada", "Bo", "Ada"]


def test_a_door_can_be_knocked_on_and_opened_or_not():
    v, events = together({"Ada": lambda m: ("knock", {"on": "Bo"}), "Bo": lambda m: ("wait", {})})
    bo = v.world.villagers["Bo"]
    bo.place = "home"
    v.turn("Ada")
    ada = v.world.villagers["Ada"]
    assert ada.place == "doorstep" and v.world.here(ada) == [] and v.world.here(bo) == []
    assert [e["type"] for e in events if e["kind"] == "interaction"] == ["knock"]
    assert "Bo did not open the door." in [t for _, t in v.memory.recent("Ada")]
    assert "Ada's door" not in card.fields(v.world, v.memory, ada)["place"] and "Bo's door" in card.fields(v.world, v.memory, ada)["place"]
    v.minds["Bo"].policy = lambda m: ("open_door", {})
    v.turn("Bo")
    assert ada.place == "home" and v.world.here(bo) == [ada] and v.world.here(ada) == [bo]
    assert [e["type"] for e in events if e["kind"] == "interaction"] == ["knock", "visit"]
    assert card.fields(v.world, v.memory, ada)["place"] == "Bo's home"
    assert not v.world.act(ada, "sleep", {})[0]                    # a guest does not sleep in someone else's bed
    assert v.world.act(ada, "move_to", {"place": "home"})[0] and v.world.here(bo) == []


def test_an_invitation_taken_up_brings_both_there():
    v, events = together({"Ada": lambda m: ("invite", {"to": "Bo", "place": "pond"}), "Bo": lambda m: ("move_to", {"place": "pond"})})
    v.turn("Ada")
    assert v.world.villagers["Ada"].place == v.world.villagers["Bo"].place == "pond"
    one = [e for e in events if e["kind"] == "interaction"][0]
    assert one["type"] == "invitation" and one["transcript"][1] == ["Bo", "comes along, and they watched the fish together", "act"]


def test_a_work_of_art_stays_on_display_and_is_seen():
    v, events = together({"Ada": lambda m: ("make_art", {"form": "song", "title": "The Well at Dawn", "about": "the cold water in the morning", "words": "Cold water, bright morning."}),
                          "Bo": lambda m: ("look", {})})
    v.turn("Ada")
    work = v.world.artworks[0]
    assert work["by"] == "Ada" and work["place"] == "plaza" and work["words"] and [e["kind"] for e in events if e["kind"] == "art"] == ["art"]
    fun = v.world.villagers["Bo"].needs["fun"]
    rec = v.turn("Bo")
    assert '"The Well at Dawn", a song by Ada' in rec["result"] and v.world.villagers["Bo"].needs["fun"] > fun
    assert "The Well at Dawn" in card.fields(v.world, v.memory, v.world.villagers["Bo"])["around"]
    ok, why = v.world.act(v.world.villagers["Ada"], "make_art", {"form": "carving", "title": "A Fish", "about": "a fish in the pond"})
    assert not ok and "wood" in why
    ada = v.world.villagers["Ada"]
    ada.place = "garden"
    ok, text = v.world.act(ada, "make_art", {"form": "painting", "title": "Carrots", "about": "the garden in rows"})
    assert ok and text.startswith("You went to the workshop. You made a painting") and ada.place == "workshop"   # going there is part of it
    v2 = village({"Ada": wait})
    v2.restore(v.state())
    assert v2.world.artworks == v.world.artworks


def test_the_card_says_where_the_others_are_and_carries_the_days_question():
    v = village({"Ada": wait, "Bo": wait})
    v.world.villagers["Ada"].place = "plaza"
    assert "A question going around" not in card.fields(v.world, v.memory, v.world.villagers["Ada"])["around"]     # only every third day
    v.world.minute = 2 * 1440 + 600
    f = card.fields(v.world, v.memory, v.world.villagers["Ada"])
    assert "Elsewhere: Bo is at home." in f["around"] and "A question going around the village today: " in f["around"]
    assert f["around"].split("today: ")[1] == card.fields(v.world, v.memory, v.world.villagers["Bo"])["around"].split("today: ")[1]


def test_memory_can_be_read_by_one_thread_while_another_writes():
    import threading
    m, errors = Memory(), []

    def read():
        try:
            for _ in range(400):
                m.recent("Ada", 8), m.relationships("Ada"), m.shared("Ada", "Bo", 3)
        except Exception as e:   # noqa: BLE001
            errors.append(e)
    t = threading.Thread(target=read)
    t.start()
    for i in range(400):
        m.add("Ada", i, f"line {i}", who="Bo")
        m.meet("Ada", "Bo", i, 0.1, 0.01)
    t.join()
    assert not errors and m.count("Ada") == 400


# ---------- money ----------
def test_coins_are_earned_and_spent_at_the_market():
    v = village({"Ada": wait})
    w, ada = v.world, v.world.villagers["Ada"]
    ada.place, ada.coins = "garden", 0
    assert w.act(ada, "work", {})[0] and ada.coins == 3
    ada.take("fish", 3)
    assert not w.act(ada, "sell", {"item": "fish"})[0]              # only at the market
    ada.place = "market"
    ok, text = w.act(ada, "sell", {"item": "fish"})
    assert ok and ada.coins == 12 and not ada.has("fish") and "9 coins" in text
    assert not w.act(ada, "buy", {"item": "armchair"})[0]           # 14 coins: two short
    assert "buy" not in {t["function"]["name"] for t in w.offered(ada, TOOLS)}      # put away until it has the coins
    ada.short = 0
    ada.wants = ["fishing rod"]
    fun = ada.needs["fun"] = 40.0
    ok, text = w.act(ada, "buy", {"item": "fishing rod"})
    assert ok and ada.coins == 0 and ada.has("fishing rod") and ada.wants == [] and ada.needs["fun"] > fun and "wanted" in text
    ada.place, w.pond = "pond", 5
    assert w.act(ada, "gather", {}) == (True, "You caught 2 fish with your fishing rod.")


def test_furniture_goes_into_ones_own_home_and_can_be_used_there():
    v = village({"Ada": wait})
    w, ada = v.world, v.world.villagers["Ada"]
    ada.place, ada.coins = "market", 30
    assert w.act(ada, "buy", {"item": "armchair"})[0] and w.act(ada, "buy", {"item": "rug"})[0]
    ok, text = w.act(ada, "use", {"object": "armchair"})
    assert ok and text.startswith("You carried it home. You put the armchair in your home.") and ada.place == "home"   # heading home is part of it
    assert w.act(ada, "use", {"object": "rug"})[0]
    assert ada.furniture == ["armchair", "rug"] and not ada.has("rug")
    ada.needs["energy"] = 50.0
    assert w.act(ada, "use", {"object": "armchair"}) == (True, "You sat in your armchair. Energy is now 62.")
    assert "In your home: armchair, rug." in card.fields(w, v.memory, ada)["around"]
    v2 = village({"Ada": wait})
    v2.restore(json.loads(json.dumps(v.state())))
    assert v2.world.villagers["Ada"].furniture == ["armchair", "rug"] and v2.world.villagers["Ada"].coins == 6


def test_a_trade_is_offered_and_accepted_or_not():
    v, events = together({"Ada": lambda m: ("trade", {"to": "Bo", "give": "fish", "want": "3 coins"}),
                          "Bo": lambda m: ("accept", {}) if "offered you" in m[1]["content"] else ("wait", {})})
    ada, bo = v.world.villagers["Ada"], v.world.villagers["Bo"]
    ada.take("fish")
    assert "accept" not in [t["function"]["name"] for t in v.world.offered(bo, TOOLS)]      # nothing on offer yet
    v.turn("Ada")
    assert bo.has("fish") and not ada.has("fish") and (ada.coins, bo.coins) == (11, 5)
    one = [e for e in events if e["kind"] == "interaction"][0]
    assert one["type"] == "trade" and one["transcript"] == [["Ada", "offers Bo a fish for 3 coins", "act"], ["Bo", "accepts", "act"]]
    assert v.world.offers == {} and abs(ada.x - bo.x) + abs(ada.y - bo.y) == 1             # and they stand next to each other
    v.minds["Bo"].policy = lambda m: ("wait", {})
    ada.take("fish")
    v.turn("Ada")
    assert ada.has("fish") and "Bo did not take your offer." in [t for _, t in v.memory.recent("Ada")]
    assert v.world.act(ada, "give", {"to": "Bo", "item": "2 coins"})[0] and (ada.coins, bo.coins) == (9, 7)


# ---------- how much is said goes by what they are to each other ----------
def test_a_line_is_cut_to_whole_sentences_by_how_well_they_get_on():
    long = "I have been thinking about the pond all morning. " * 12
    assert trim("Hello there.", 18) == "Hello there." and len(trim(long, 18).split()) == 18 and trim(long, 18).endswith("morning.") and len(trim(long, 10).split()) == 9
    assert len(trim("word " * 60, 18).split()) == 18
    varied = " ".join(f"Then on day {i} I walked to the {p} and found {i + 2} {t} there." for i, (p, t) in enumerate(
        [("pond", "fish"), ("garden", "carrots"), ("forest", "mushrooms"), ("orchard", "apples"), ("meadow", "flowers"), ("well", "stones")]))
    v, events = together({"Ada": lambda m: ("talk", {"to": "Bo", "text": varied}), "Bo": wait})
    assert v.level("Ada", "Bo") == 1
    v.turn("Ada")
    said = [e for e in events if e["kind"] == "turn" and e["tool"] == "talk"][0]["args"]["text"]
    assert len(said.split()) <= DEPTH[1][0]
    for _ in range(8):
        v.memory.meet("Ada", "Bo", 10, -0.5, -0.1)
        v.memory.meet("Bo", "Ada", 10, 0.5, 0.1)
    assert v.level("Ada", "Bo") == 0 and "Bo (a rival:" in card.fields(v.world, v.memory, v.world.villagers["Ada"])["others"]
    for _ in range(16):
        v.memory.meet("Ada", "Bo", 10, 0.5, 0.1)
    assert v.level("Ada", "Bo") == 4                                 # both close friends now


def test_nobody_is_offered_the_place_where_it_is_and_idling_ends():
    v = village({"Ada": wait})
    w, ada = v.world, v.world.villagers["Ada"]
    places = lambda: next(t for t in w.offered(ada, TOOLS) if t["function"]["name"] == "move_to")["function"]["parameters"]["properties"]["place"]["enum"]  # noqa: E731
    assert "home" not in places() and "market" in places()
    w.act(ada, "move_to", {"place": "plaza"})
    assert "plaza" not in places() and "home" in places()
    w.minute += 180
    assert "You have been at the plaza for 3 hours." in card.fields(w, v.memory, ada)["around"]
    for tool in ("look", "wait", "look"):
        w.act(ada, tool, {})
    assert not {"look", "wait"} & {t["function"]["name"] for t in w.offered(ada, TOOLS)}


def test_a_door_is_knocked_on_only_while_its_owner_is_awake_at_home():
    v, events = together({"Ada": wait, "Bo": wait})
    ada, bo = v.world.villagers["Ada"], v.world.villagers["Bo"]
    offered = lambda: {t["function"]["name"] for t in v.world.offered(ada, TOOLS)}   # noqa: E731
    assert "knock" not in offered() and not v.world.act(ada, "knock", {"on": "Bo"})[0]      # Bo is out
    bo.place = "home"
    assert "knock" in offered()
    bo.asleep = True
    assert "knock" not in offered() and not v.world.act(ada, "knock", {"on": "Bo"})[0]      # Bo is asleep
    bo.asleep = False
    assert v.world.act(ada, "knock", {"on": "Bo"})[0] and ada.place == "doorstep"
    bo.place = "garden"                                                                     # Bo goes out by the back
    v.turn("Ada")
    assert ada.place == "plaza" and any("not at home any more" in t for _, t in v.memory.recent("Ada"))


def test_a_usual_bedtime_is_on_the_card_and_follows_what_is_done():
    v = village({"Ada": wait})
    w, ada = v.world, v.world.villagers["Ada"]
    assert ada.bedtime in range(20 * 60, 23 * 60 + 1)
    ada.bedtime, ada.needs["energy"] = 21 * 60, 95.0
    w.minute = 20 * 60
    f = card.fields(w, v.memory, ada)["around"]
    assert "Your usual bedtime is 21:00." in f and "past your bedtime" not in f
    assert not w.act(ada, "sleep", {})[0]                           # rested, and not bedtime yet
    w.minute = 23 * 60
    assert "It is past your bedtime." in card.fields(w, v.memory, ada)["around"]
    assert w.act(ada, "sleep", {})[0] and ada.bedtime == 21 * 60 + 30      # up two hours late: the habit moves a quarter of the way
    w.advance(120)
    assert ada.asleep                                               # full of energy by now, but it is still night
    w.advance(5 * 60 + 10)
    assert not ada.asleep


def test_steady_work_pays_more_and_the_stall_holds_and_prices_what_is_sold_to_it():
    v, events = together({"Ada": wait, "Bo": wait})
    w, ada, bo = v.world, v.world.villagers["Ada"], v.world.villagers["Bo"]
    ada.place, ada.coins, ada.needs["energy"] = "garden", 0, 100.0
    pays = []
    for i in range(5):
        before = ada.coins
        ada.recent_calls, ada.needs["energy"] = [], 100.0
        assert w.act(ada, "work", {})[0]
        pays.append(ada.coins - before)
    assert pays == [3, 3, 3, 3, 4] and ada.skills == {"garden": 5}
    ada.place = bo.place = "market"
    ada.take("fish", 8)
    before = ada.coins
    ok, text = w.act(ada, "sell", {"item": "fish"})
    assert ok and w.market == {"fish": 8} and ada.coins - before < 8 * 3 and "pays less" in text     # a glut
    assert "8 fish (5 coins each)" in card.fields(w, v.memory, bo)["around"]
    bo.coins = 6
    assert w.act(bo, "buy", {"item": "fish"})[0] and bo.has("fish") and bo.coins == 1 and w.market["fish"] == 7
    assert not w.act(bo, "buy", {"item": "apple"})[0]                # the stall has none
    assert "What the others here carry: Bo: 1 fish." in card.fields(w, v.memory, ada)["around"]
    assert ada.turns == 6 and ada.money_turns == 6


def test_an_outing_accepted_is_gone_on_and_a_date_needs_liking_and_makes_a_couple():
    v, events = together({"Ada": lambda m: ("invite", {"to": "Bo", "place": "pond"}), "Bo": lambda m: ("accept", {}) if "Call accept" in m[1]["content"] else ("wait", {})})
    ada, bo = v.world.villagers["Ada"], v.world.villagers["Bo"]
    v.turn("Ada")
    assert ada.place == bo.place == "pond" and "You went to the pond with Ada, and you watched the fish together." in [t for _, t in v.memory.recent("Bo")]
    one = [e for e in events if e["kind"] == "interaction"][-1]
    assert one["type"] == "invitation" and one["transcript"][1] == ["Bo", "comes along, and they watched the fish together", "act"]
    assert not v.world.act(ada, "invite", {"to": "Bo", "place": "meadow", "as": "date"})[0]           # they hardly know each other
    for _ in range(4):
        v.memory.meet("Ada", "Bo", 10, 0.5, 0.1)
    v.minds["Ada"].policy = lambda m: ("invite", {"to": "Bo", "place": ["meadow", "campfire", "orchard"][v.world.dates.get("Ada|Bo", 0) % 3], "as": "date"})
    before = v.memory.relationship("Bo", "Ada")
    for _ in range(3):
        ada.recent_calls = []
        v.turn("Ada")
    assert v.world.dates == {"Ada|Bo": 3} and [e["type"] for e in events if e["kind"] == "interaction"][-1] == "date"
    assert v.memory.relationship("Bo", "Ada")["affinity"] >= (before["affinity"] if before else 0) + 0.44
    assert ("Ada", "Bo") in v.world.proposals and ("Bo", "Ada") in v.world.proposals and [e for e in events if e["kind"] == "couple"]
    assert "You have been on dates with: Bo." in card.fields(v.world, v.memory, ada)["around"]


def test_three_questions_running_are_not_accepted_and_the_card_says_who_was_just_talked_with():
    lines = iter(["How are you today?", "What are you doing?", "Where are you going next?", "I picked four carrots this morning."])
    v, events = together({"Ada": lambda m: ("talk", {"to": "Bo", "text": next(lines)}), "Bo": wait})
    for _ in range(2):
        v.turn("Ada")
        v.world.advance(60)
    rec = v.turn("Ada")
    assert rec["args"]["text"] == "I picked four carrots this morning." and "all questions" in rec["tries"][0]["error"]
    v.last_talk[frozenset(("Ada", "Bo"))] = v.world.minute
    v.memory.meet("Ada", "Bo", v.world.minute, 0.2, 0.05)
    assert "you two have just talked" in card.fields(v.world, v.memory, v.world.villagers["Ada"])["others"]


def test_arriving_where_someone_is_gives_a_turn_at_once():
    calls = iter([("move_to", {"place": "pond"}), ("talk", {"to": "Bo", "text": "Hello Bo, I have just come from home."})])
    seen = []

    def ada(m):
        seen.append(m[1]["content"])
        return next(calls, ("wait", {}))
    v = village({"Ada": ada, "Bo": wait})
    v.world.villagers["Bo"].place = "pond"
    events = []
    v.listeners.append(events.append)
    v.turn("Ada")
    assert "You have just arrived. Bo is here." in seen[1]
    assert [e["tool"] for e in events if e["kind"] == "turn" and e["name"] == "Ada"] == ["move_to", "talk"]


def test_only_what_can_be_done_here_and_now_is_on_offer():
    v, events = together({"Ada": wait, "Bo": wait})
    w, ada, bo = v.world, v.world.villagers["Ada"], v.world.villagers["Bo"]
    w.minute = 12 * 60
    names = lambda x: {t["function"]["name"] for t in w.offered(x, TOOLS)}   # noqa: E731
    assert {"talk", "interact", "invite"} <= names(ada) and not {"cook", "eat", "gather", "wash", "play", "sleep", "open_door"} & names(ada)
    ada.take("vegetable", 2)
    assert "eat" in names(ada) and "cook" not in names(ada)
    assert w.act(ada, "eat", {"item": "2 vegetables"})[0] and ada.carries == {"vegetable": 1}
    ada.place = "kitchen"
    assert "cook" in names(ada) and not {"talk", "interact", "give", "trade"} & names(ada)      # alone there
    ada.place = "pond"
    assert {"gather", "wash", "play"} <= names(ada)
    assert v.world.act(bo, "make_art", {"form": "song", "title": "Morning", "about": "the first light"})[0]
    assert not v.world.act(bo, "make_art", {"form": "song", "title": "morning!", "about": "the same again"})[0]
