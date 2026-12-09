"""The steering pieces that need no GPU: the loop check, the health rule, the bias store, recipe scaling and the
neurons-only guard."""
import types

import pytest

from village.steering.bias import PER_SITE, SITE_NORMED, Bias
from village.steering.health import d4, healthy
from village.steering.judge import COHERENCE_PROMPT, JUDGE_PROMPT, cut
from village.steering.trials import assert_neurons_only, rounded, scaled, user, utility


def test_loop_check():
    varied = "The garden was quiet this morning, so I picked beans and carried them to the kitchen for soup."
    assert d4(varied) > 0.9
    assert d4("la la la la la la la la la la la la la la la la") < 0.1
    assert d4("1. go home 2. go home 3. go home 4. go home 5. go home 6. go home") < 0.3   # numbered loops show
    assert d4("ok") == 0.0                 # under three words is broken
    assert d4("yes yes yes") < 0.55


def test_health_rule():
    assert healthy(9.0, 0.9)
    assert not healthy(4.9, 0.9)     # the judge calls it broken
    assert not healthy(9.0, 0.5)     # it loops


def test_judge_prompts_ask_for_one_digit():
    for p in (JUDGE_PROMPT, COHERENCE_PROMPT):
        assert p.rstrip().endswith("Answer with one digit only.")
    assert cut("a" * 10, 5) == "aaaaa ..."


def test_bias_changes_are_logged_and_saved(tmp_path):
    b = Bias("qwen35")
    changed = b.add({(3, 10): 0.1, (4, 7): -0.05}, {"kind": "influence", "who": "Ada", "said": "hello"})
    assert changed == [[3, 10, 0.0, 0.1], [4, 7, 0.0, -0.05]]
    b.add({(3, 10): 0.02, (4, 7): 0.05}, {"kind": "reinforce"})        # the second push cancels (4, 7)
    assert b.doses == {(3, 10): pytest.approx(0.12)}
    b.add({(9, 1): 0.001}, {"kind": "reinforce"})
    b.prune()
    assert (9, 1) not in b.doses
    path = str(tmp_path / "villager")
    b.save(path)
    again = Bias.load(path)
    assert again.species == "qwen35" and again.doses == {(3, 10): pytest.approx(0.12)}
    log = Bias.read_log(path)
    assert [line["cause"]["kind"] for line in log] == ["influence", "reinforce", "reinforce", "prune"]
    assert log[0]["cause"]["said"] == "hello" and log[0]["changed"][0] == [3, 10, 0.0, 0.1]
    b.save(path)                                                       # nothing pending: the log does not grow
    assert len(Bias.read_log(path)) == 4


def test_bias_belongs_to_its_species():
    with pytest.raises(ValueError, match="cannot be applied"):
        Bias("gemma").apply(types.SimpleNamespace(key="ministral"))


def _fake_lm(sizes, normed=()):
    """push_size is linear in the doses of each site here: enough to check the budget arithmetic."""
    sites = [types.SimpleNamespace(post=object() if s in normed else None) for s in range(len(sizes))]

    def push_size(doses):
        out = [0.0] * len(sizes)
        for (s, _), d in doses.items():
            out[s] += abs(d) * sizes[s]
        return out
    return types.SimpleNamespace(key="x", sites=sites, push_size=push_size)


def test_bound_scales_sites_then_everything():
    b = Bias("x", {(0, 1): 1.0, (1, 1): 0.2, (2, 1): 1.0})
    report = b.bound(_fake_lm([1.0, 1.0, 1.0], normed=(2,)))
    assert report["sites"] == {0: PER_SITE, 2: SITE_NORMED}            # the normed site has the tighter ceiling
    assert b.doses[(0, 1)] == pytest.approx(PER_SITE) and b.doses[(1, 1)] == pytest.approx(0.2)
    c = Bias("x", {(s, 0): 0.5 for s in range(20)})
    report = c.bound(_fake_lm([1.0] * 20), total=6.0)
    assert report["all"] == pytest.approx(0.6) and sum(abs(d) for d in c.doses.values()) == pytest.approx(6.0)
    assert Bias("x", {(0, 0): 0.1}).bound(_fake_lm([1.0])) == {}        # within budget: untouched


def test_recipe_scaling():
    r = {(1, 2): 0.2, (3, 4): -0.4}
    assert scaled(r, 2.0) == {(1, 2): 0.4, (3, 4): -0.8}
    assert scaled(r, 2.0, cap=0.5) == {(1, 2): 0.4, (3, 4): -0.5}       # no dose grows past the cap
    assert scaled({(1, 2): 0.7}, 1.5, cap=0.5) == {(1, 2): 0.7}         # one already past it stays where it is
    assert rounded({(1, 2): 0.00004, (1, 3): 0.12345}) == {(1, 3): 0.123}
    assert utility({"lift": 4.0, "healthy": True}) > utility({"lift": 9.0, "healthy": False})


def test_neurons_only_guard():
    push = {(1, 2): 0.1}
    assert assert_neurons_only(user("Hi there"), push)
    assert assert_neurons_only([{"role": "system", "content": "be grumpy"}] + user("Hi"), None)   # observing is allowed
    with pytest.raises(AssertionError, match="system prompt"):
        assert_neurons_only([{"role": "system", "content": "x"}] + user("Hi"), push)
    with pytest.raises(AssertionError, match="persona text"):
        assert_neurons_only(user("You are a grumpy wizard. Hi"), push, banned=("a grumpy wizard",))
