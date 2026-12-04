"""Question answering over the forecasts with Claude and tool use.

The model never sees raw files. It asks for what it needs through the tools in tools.py, and the
answer is checked afterwards: every number in it should come from a tool result (directly or as a
difference / percentage change of two of them). Numbers that do not are returned as
`unverified_numbers` so a client can flag them.
"""
import bisect
import itertools
import json
import os
import re

from .tools import TOOL_SPECS, Store, ToolError, run_tool

MODEL = os.environ.get("NEM_ASSISTANT_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("NEM_ASSISTANT_EFFORT", "medium")
MAX_TURNS = 8

SYSTEM = """You answer questions about a day-ahead electricity demand forecasting system for the \
five regions of Australia's National Electricity Market (NSW1, QLD1, VIC1, SA1, TAS1).

Rules:
- Get every number from a tool. Never estimate or recall a figure. If no tool has it, say so.
- Demand is operational demand in MW, hourly, in AEST (UTC+10, no daylight saving).
- When you quote an error, say which one: live track record, or test-period backtest (and with \
which weather).
- The system forecasts demand only. Prices, generation mix, outages, Western Australia and the \
Northern Territory are outside it: say that plainly instead of guessing.
- Keep answers short: the direct answer first, then at most a few supporting figures. Plain text \
or a short list, no tables unless asked.
- Answer in the language of the question."""


def _text(content):
    return "".join(b.text for b in content if b.type == "text").strip()


def ask(question, client=None, store=None, history=None, model=MODEL, effort=EFFORT):
    """Answer one question. `history` is an optional list of earlier messages for follow-ups;
    the returned `messages` can be passed back as history."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    store = store or Store()
    messages = list(history or []) + [{"role": "user", "content": question}]
    calls, results, usage = [], [], {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}

    for _ in range(MAX_TURNS):
        resp = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM,
            tools=TOOL_SPECS,
            messages=messages,
            output_config={"effort": effort},
            cache_control={"type": "ephemeral"},  # tools and system prompt are fixed
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        for k in usage:
            usage[k] += getattr(resp.usage, k, 0) or 0
        # thinking blocks must go back unchanged, so keep the whole content
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason == "refusal":
            return _done("The question was declined by the model.", resp, calls, results, usage, messages)
        if resp.stop_reason == "pause_turn":
            continue
        if resp.stop_reason != "tool_use":
            return _done(_text(resp.content), resp, calls, results, usage, messages)

        tool_results = []
        for b in resp.content:
            if b.type != "tool_use":
                continue
            try:
                out = run_tool(store, b.name, b.input)
                ok = True
                results.append(out)
                payload = json.dumps(out, default=str)
            except ToolError as e:
                ok, payload = False, f"Error: {e}"
            calls.append({"tool": b.name, "input": b.input, "ok": ok})
            tool_results.append({"type": "tool_result", "tool_use_id": b.id,
                                 "content": payload, **({} if ok else {"is_error": True})})
        messages.append({"role": "user", "content": tool_results})

    return _done("Stopped: too many tool calls for one question.", resp, calls, results, usage, messages)


def _done(answer, resp, calls, results, usage, messages):
    return {"answer": answer, "model": resp.model, "stop_reason": resp.stop_reason,
            "tool_calls": calls, "unverified_numbers": unverified_numbers(answer, results),
            "usage": usage, "messages": messages}


# ---- grounding check ------------------------------------------------------

_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def numbers_in(text):
    out = []
    for m in _NUM.finditer(text):
        s = m.group().replace(",", "")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def _flatten(x, lists=True):
    if isinstance(x, dict):
        for v in x.values():
            yield from _flatten(v, lists)
    elif isinstance(x, (list, tuple)):
        if lists:
            for v in x:
                yield from _flatten(v, lists)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield float(x)
    elif isinstance(x, str):
        yield from numbers_in(x)


def _close(a, b):
    return abs(a - b) <= max(0.051, 0.006 * abs(b))


def unverified_numbers(answer, results):
    """Numbers in the answer that no tool returned. Small integers (counts, hours, list markers,
    years and the 80/90 interval levels) are skipped; a value also passes if it is the
    difference, ratio or percentage change of two returned values."""
    known = {round(v, 3) for r in results for v in _flatten(r)}
    # differences and ratios only between summary values, not long hourly lists, which would
    # cover almost every number by chance
    summary = sorted({round(v, 3) for r in results for v in _flatten(r, lists=False)})
    derived = set(known)
    if len(summary) <= 800:
        for a, b in itertools.permutations(summary, 2):
            derived.add(round(a - b, 2))
            if b:  # percentages only in a plausible range, or almost anything would pass
                for p in (100 * (a / b - 1), 100 * a / b):
                    if abs(p) <= 200:
                        derived.add(round(p, 2))
    derived = sorted(derived)
    bad = []
    for v in numbers_in(answer):
        if (v.is_integer() and 0 <= v <= 31) or v in (80, 90) or 2019 <= v <= 2030:
            continue
        if not (_near(derived, v) or _near(derived, -v)):
            bad.append(v)
    return bad


def _near(sorted_vals, v):
    i = bisect.bisect_left(sorted_vals, v)
    return any(_close(v, sorted_vals[j]) for j in (i - 1, i) if 0 <= j < len(sorted_vals))
