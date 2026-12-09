"""A tolerant parser for one tool call in a villager's raw output.

Every species writes tool calls in its own native format, and small models drift from it, so the parser accepts all
of these and validates the result against the tool schemas:

  <tool_call>{"name": "talk", "arguments": {...}}</tool_call>             Qwen, Hermes, SmolLM3, Granite
  <tool_call><function=talk><parameter=to>Ada</parameter></function>      Qwen3.5 (XML form)
  [TOOL_CALLS]talk[ARGS]{...}   [TOOL_CALLS]talk{...}   [TOOL_CALLS][{...}]  Mistral
  <|tool_call>call:talk{to:<|"|>Ada<|"|>,text:<|"|>hi<|"|>}<tool_call|>     Gemma 4
  <|tool_call|>[{"name": ..., "arguments": ...}]<|/tool_call|>             Phi
  <tool_call>talk<arg_key>to</arg_key><arg_value>Ada</arg_value></tool_call>  Spark
  {"name": "talk", "parameters": {...}}   {"function": {...}}   {"tool": "talk", ...}   bare JSON
  talk(to="Ada", text="hi")                                                python-call form
  wait                                                                     a bare tool name without arguments

parse() returns (name, args) or raises ToolParseError whose message is the short factual line the villager is shown
before a retry.
"""
import ast
import json
import re

from village.models.adapters import tools_block  # noqa: F401  (the fallback tool instruction lives with the adapters)

THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
ARG_KEYS = ("arguments", "parameters", "args", "input", "params")


class ToolParseError(ValueError):
    pass


def _objects(text):
    """Every outermost balanced {...} span in text, string-aware."""
    out, depth, start, quote, esc = [], 0, None, None, False
    for i, ch in enumerate(text):
        if quote:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
            continue
        if ch == '"' or (ch == "'" and depth):
            quote = ch
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                out.append(text[start:i + 1])
    if depth and start is not None:   # cut off before the closing brace: close what is open
        out.append(text[start:] + ('"' if quote else "") + "}" * depth)
    return out


def _loads(s):
    for f in (json.loads, ast.literal_eval):
        try:
            v = f(s)
            if isinstance(v, (dict, list)):
                return v
        except Exception:
            pass
    try:  # Gemma-style: unquoted keys, <|"|> as the quote
        t = re.sub(r'([{,]\s*)([A-Za-z_]\w*)\s*:', r'\1"\2":', s.replace('<|"|>', '"'))
        v = json.loads(t)
        return v if isinstance(v, (dict, list)) else None
    except Exception:
        return None


def _from_obj(o, names):
    """(name, args) from one decoded JSON object, or None."""
    if not isinstance(o, dict):
        return None
    if isinstance(o.get("function"), dict):
        o = o["function"]
    name = o.get("name") or o.get("tool") or o.get("function") or o.get("action") or o.get("tool_name")
    if isinstance(name, str):
        args = next((o[k] for k in ARG_KEYS if k in o), None)
        if isinstance(args, str):
            args = _loads(args) or {}
        if args is None:   # arguments written next to the name
            args = {k: v for k, v in o.items() if k not in ("name", "tool", "function", "action", "tool_name", "type", "id")}
        return name.strip(), args if isinstance(args, dict) else {}
    if len(o) == 1:   # {"talk": {...}}
        k, v = next(iter(o.items()))
        if k in names and isinstance(v, dict):
            return k, v
    return None


def _candidates(text, names):
    # Mistral: [TOOL_CALLS]name[ARGS]{...} / [TOOL_CALLS]name{...}
    for m in re.finditer(r"\[TOOL_CALLS\]\s*([\w\-]+)\s*(?:\[ARGS\])?\s*", text):
        objs = _objects(text[m.end():])
        yield m.group(1), (_loads(objs[0]) if objs else {}) or {}
    # Gemma 4: call:name{...}
    for m in re.finditer(r"call:\s*([\w\-]+)\s*", text):
        objs = _objects(text[m.end():]) if text[m.end():m.end() + 1] == "{" else []
        yield m.group(1), (_loads(objs[0]) if objs else {}) or {}
    # Spark / GLM: <tool_call>name<arg_key>key</arg_key><arg_value>value</arg_value></tool_call>
    for m in re.finditer(r"<tool_call>\s*([\w\-]+)\s*((?:<arg_key>.*?</arg_key>\s*<arg_value>.*?</arg_value>\s*)*)", text, re.DOTALL):
        yield m.group(1), {k.strip(): v.strip() for k, v in
                           re.findall(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", m.group(2), re.DOTALL)}
    # Qwen XML: <function=name><parameter=key>value</parameter>
    for m in re.finditer(r"<function=([\w\-]+)>(.*?)(?:</function>|$)", text, re.DOTALL):
        yield m.group(1), {k: v.strip() for k, v in re.findall(r"<parameter=([\w\-]+)>(.*?)(?:</parameter>|$)", m.group(2), re.DOTALL)}
    # JSON objects anywhere (inside tags, code fences, lists)
    for s in _objects(text):
        o = _loads(s)
        for x in (o if isinstance(o, list) else [o]):
            got = _from_obj(x, names)
            if got:
                yield got
    # a tool name directly followed by a JSON object: move_to {"place": "garden"}, also with the arguments wrapped
    # as a schema, move_to {"type": "object", "properties": {"place": "garden"}} (Phi-4-mini-instruct does this)
    for m in re.finditer(r"\b(" + "|".join(map(re.escape, names)) + r")\s*:?\s*(?=\{)", text):
        objs = _objects(text[m.end():])
        o = _loads(objs[0]) if objs else None
        if isinstance(o, dict):
            inner = o.get("properties") if isinstance(o.get("properties"), dict) else next(
                (o[k] for k in ARG_KEYS if isinstance(o.get(k), dict)), o)
            yield m.group(1), inner
    # python-call form: name(key="value")
    for m in re.finditer(r"\b(" + "|".join(map(re.escape, names)) + r")\s*\(([^()]*)\)", text):
        try:
            call = ast.parse(f"f({m.group(2)})", mode="eval").body
            yield m.group(1), {k.arg: ast.literal_eval(k.value) for k in call.keywords}
        except Exception:
            continue
    # a bare tool name, alone or followed by one value: "wait", "call gather", "move_to: home"
    bare = re.sub(r"<[^>]*>|\[[A-Z_]+\]|[`*]", "", text).strip().rstrip(".")
    m = re.fullmatch(r"(?:call\s+)?(" + "|".join(map(re.escape, names)) + r")\s*[:=\-]?\s*([\w ]{0,24})", bare)
    if m:
        yield m.group(1), ({"_single": m.group(2).strip()} if m.group(2).strip() else {})


def parse(raw, tools):
    """The first valid tool call in raw output: (name, args). Raises ToolParseError with a factual one-liner."""
    schema = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    text = THINK_RE.sub("", raw or "")
    if "</think>" in text:   # reasoning whose opening tag was part of the prompt: everything up to its end
        text = text.rsplit("</think>", 1)[1]
    reason = "No tool call found. Call exactly one tool."
    for name, args in _candidates(text, list(schema)):
        if name not in schema:
            reason = f'Unknown tool "{name}". Tools: {", ".join(schema)}.'
            continue
        props, req = schema[name]["properties"], schema[name]["required"]
        if "_single" in args:   # one bare value: it can only be the tool's single required argument
            args = {req[0]: args["_single"]} if len(req) == 1 else {}
        clean = {k: (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)).strip()
                 for k, v in args.items() if k in props and v is not None}
        missing = [k for k in req if not clean.get(k)]
        if missing:
            reason = f'Tool "{name}" needs: {", ".join(missing)}.'
            continue
        bad = [k for k, v in clean.items() if "enum" in props[k] and v not in props[k]["enum"]]
        if bad:
            k = bad[0]
            reason = f'"{clean[k]}" is not a valid {k}. Choose one of: {", ".join(props[k]["enum"])}.'
            continue
        return name, clean
    raise ToolParseError(reason)
