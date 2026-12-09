"""The tolerant tool-call parser on every native format the eight species write (no GPU needed)."""
import pytest

from village.world.toolcall import ToolParseError, parse, tools_block
from village.world.tools import TOOLS

TALK = ("talk", {"to": "Ada", "text": "hi there"})
CASES = [
    ('<tool_call>\n{"name": "talk", "arguments": {"to": "Ada", "text": "hi there"}}\n</tool_call>', TALK),
    ('<tool_call>\n<function=talk>\n<parameter=to>\nAda\n</parameter>\n<parameter=text>\nhi there\n</parameter>\n</function>\n</tool_call>', TALK),
    ('[TOOL_CALLS]talk[ARGS]{"to": "Ada", "text": "hi there"}', TALK),
    ('[TOOL_CALLS]talk{"to": "Ada", "text": "hi there"}', TALK),
    ('[TOOL_CALLS][{"name": "talk", "arguments": {"to": "Ada", "text": "hi there"}}]', TALK),
    ('<|tool_call>call:talk{to:<|"|>Ada<|"|>,text:<|"|>hi there<|"|>}<tool_call|>', TALK),
    ('<|tool_call|>[{"name": "talk", "arguments": {"to": "Ada", "text": "hi there"}}]<|/tool_call|>', TALK),
    ('```json\n{"name": "talk", "parameters": {"to": "Ada", "text": "hi there"}}\n```', TALK),
    ('{"function": {"name": "talk", "arguments": "{\\"to\\": \\"Ada\\", \\"text\\": \\"hi there\\"}"}}', TALK),
    ('{"tool": "talk", "to": "Ada", "text": "hi there"}', TALK),
    ('I will greet her. talk(to="Ada", text="hi there")', TALK),
    ('<think>\nmaybe move_to(place="pond")?\n</think>\n\n<tool_call>{"name": "talk", "arguments": {"to": "Ada", "text": "hi there"}}</tool_call>', TALK),
    ('<tool_call>talk<arg_key>to</arg_key><arg_value>Ada</arg_value><arg_key>text</arg_key><arg_value>hi there</arg_value></tool_call>', TALK),
    ("I'll cook.<tool_call>cook<arg_key>item</arg_key><arg_value>vegetables</arg_value></tool_call>", ("cook", {})),
    ('maybe move_to(place="pond")? No, greet her.</think><tool_call>gather</tool_call>', ("gather", {})),
    ('<tool_call>{"name": "move_to", "arguments": {"place": "garden"}}', ("move_to", {"place": "garden"})),   # cut off
    ('<tool_call>{"name": "look", "arguments": {}}</tool_call>', ("look", {})),
    ('<|tool_call>call:wait{}<tool_call|>', ("wait", {})),
    ('wait', ("wait", {})),
    ('<tool_call>{"name": "eat", "arguments": {"item": "meal", "extra": 1}}</tool_call>', ("eat", {"item": "meal"})),
]


@pytest.mark.parametrize("raw,want", CASES)
def test_formats(raw, want):
    assert parse(raw, TOOLS) == want


@pytest.mark.parametrize("raw,needle", [
    ("I think I will go for a walk.", "No tool call"),
    ('<tool_call>{"name": "fly", "arguments": {}}</tool_call>', "Unknown tool"),
    ('<tool_call>{"name": "talk", "arguments": {"to": "Ada"}}</tool_call>', "needs: text"),
    ('<tool_call>{"name": "move_to", "arguments": {"place": "moon"}}</tool_call>', "not a valid place"),
])
def test_errors(raw, needle):
    with pytest.raises(ToolParseError, match=needle):
        parse(raw, TOOLS)


def test_first_valid_call_wins():
    raw = ('<tool_call>{"name": "fly", "arguments": {}}</tool_call>'
           '<tool_call>{"name": "wash", "arguments": {}}</tool_call>')
    assert parse(raw, TOOLS) == ("wash", {})


def test_tools_block_lists_every_tool():
    block = tools_block(TOOLS)
    assert all(f'"name": "{t["function"]["name"]}"' in block for t in TOOLS)
    assert "<tool_call>" in block


@pytest.mark.parametrize("raw,want", [
    ("move_to home", ("move_to", {"place": "home"})),
    ("move_to: home", ("move_to", {"place": "home"})),
    ("call gather", ("gather", {})),
    ("**look**.", ("look", {})),
    ('move_to {"type": "object", "properties": {"place": "garden"}}', ("move_to", {"place": "garden"})),
    ('move_to {"place": "garden"}', ("move_to", {"place": "garden"})),
    ('talk: {"arguments": {"to": "Ada", "text": "hi there"}}', ("talk", {"to": "Ada", "text": "hi there"})),
])
def test_loose_forms(raw, want):
    assert parse(raw, TOOLS) == want
