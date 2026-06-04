"""
Insurance Recommendation System — CLI entry point.

Drives the conversation_engine turn-by-turn. The engine:
  1. Chats with the user to gather insurance requirements.
  2. After each turn, assesses whether enough info has been collected.
  3. When sufficient, automatically calls the recommendation_engine workflow,
     which crawls comparefirst.sg, computes ROI, and generates claim simulators.

Usage:
    uv run main.py
"""

import logging
import sys

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def main() -> None:
    from conversation_engine.graph import app
    from conversation_engine.state import ConversationState

    print("\n" + "=" * 60)
    print("  Insurance Recommendation System (Singapore)")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 60 + "\n")

    state: ConversationState = {
        "messages": [],
        "user_profile": None,
        "is_sufficient": False,
        "missing_fields": [],
        "sufficiency_reason": "",
        "recommendation_result": None,
        "turn_count": 0,
    }

    # Opening greeting
    state = app.invoke(state)
    _print_last_assistant(state)

    # Conversation loop
    while state.get("recommendation_result") is None:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "bye"):
            print("Goodbye!")
            break

        state["messages"].append({"role": "user", "content": user_input})
        state = app.invoke(state)
        _print_last_assistant(state)

    # Final summary
    result = state.get("recommendation_result")
    if result and "error" not in result:
        policies = result.get("policies", [])
        simulators = result.get("simulator_paths", {})
        print(f"\n[Done] {len(policies)} policies found, "
              f"{len(simulators)} simulators generated.")
        if simulators:
            print("Simulator files:")
            for name, path in simulators.items():
                print(f"  {name}:\n    {path}")
    print()


def _print_last_assistant(state: dict) -> None:
    messages = state.get("messages", [])
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            print(f"\nAssistant: {msg['content']}\n")
            return


if __name__ == "__main__":
    main()
