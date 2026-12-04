"""Ask the forecast assistant from the command line.

  python -m assistant "Which region peaks highest today?"
  python -m assistant            # interactive, keeps the conversation
"""
import sys

from .agent import ask
from .tools import Store


def show(r):
    print(r["answer"])
    tools = ", ".join(c["tool"] for c in r["tool_calls"]) or "none"
    print(f"\n[tools: {tools} | tokens in {r['usage']['input_tokens']} out {r['usage']['output_tokens']}]")
    if r["unverified_numbers"]:
        print(f"[not found in tool results: {r['unverified_numbers']}]")


def main():
    store = Store()
    if len(sys.argv) > 1:
        show(ask(" ".join(sys.argv[1:]), store=store))
        return
    history = []
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            r = ask(q, store=store, history=history)
            history = r["messages"]
            show(r)


if __name__ == "__main__":
    main()
