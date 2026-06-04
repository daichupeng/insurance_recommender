from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

logger = logging.getLogger(__name__)

_llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

_SYSTEM_PROMPT = """You are an insurance advisor gathering specific information from a user.
You will receive a list of fields needed and the user's raw response.
Your task is to extract structured answers from the user's message.

Rules:
- Return ONLY the fields that were explicitly provided by the user — do not invent or infer values for fields the user did not address.
- For "select" type fields, map the user's answer to one of the provided option values exactly.
- For "boolean" type fields, interpret affirmative responses (yes, true, correct) as true; negative (no, false, not) as false.
- For "number" or "integer" fields, extract the numeric value only (no units or labels).
- If a field was not clearly addressed, omit it from the answers dict entirely.
"""


class _AnswerItem(BaseModel):
    key: str = Field(description="The field key exactly as given in the fields list.")
    value: str = Field(description="The extracted value as a string. For booleans use 'true'/'false'. For numbers use digits only.")

class _ParsedAnswers(BaseModel):
    answers: List[_AnswerItem] = Field(
        description=(
            "List of extracted answers. Include ONLY fields the user explicitly addressed. "
            "Omit any field the user did not answer."
        )
    )


def _coerce(value: str, field_type: str) -> Any:
    """Convert a string value to the appropriate Python type based on field_type."""
    try:
        if field_type == "integer":
            return int(value)
        if field_type == "number":
            return float(value)
        if field_type == "boolean":
            return value.lower() in ("true", "yes", "1", "y")
    except (ValueError, AttributeError):
        pass
    return value  # text and select stay as strings; also fallback for parse failures


@dataclass
class FieldRequest:
    key: str
    label: str
    type: str  # "number" | "integer" | "boolean" | "text" | "select"
    options: List[dict] = field(default_factory=list)  # for "select": [{"value": ..., "label": ...}]
    description: str = ""
    default: Any = None


class Conversation:
    """Stateless multi-turn conversation helper.

    Receives conversation history from the planner, conducts a focused sub-dialogue
    to resolve specific fields, and returns the updated history to the planner.
    Does not maintain any state between calls.

    Args:
        ask_fn: Optional callable ``(question: str) -> str`` used to obtain the
            user's reply instead of stdin.  When None the helper falls back to
            ``input()`` (CLI mode).
    """

    MAX_ROUNDS: ClassVar[int] = 3

    def __init__(self, ask_fn: Optional[Any] = None) -> None:
        self._parser = _llm.with_structured_output(_ParsedAnswers)
        self._ask_fn = ask_fn

    def ask(
        self,
        context: str,
        fields_needed: List[FieldRequest],
        history: List[dict],
    ) -> Tuple[Dict[str, Any], List[dict]]:
        """Conduct a focused multi-turn dialogue to collect values for the given fields.

        Args:
            context: Why we are asking (displayed to the user as framing).
            fields_needed: Fields to collect values for.
            history: Current conversation history (owned by planner); will be extended.

        Returns:
            Tuple of (answers_dict, updated_history). answers_dict maps field key →
            collected value. Fields that could not be resolved are absent from the dict.
        """
        history = list(history)  # work on a copy
        answers_collected: Dict[str, Any] = {}

        for round_no in range(self.MAX_ROUNDS):
            remaining = [f for f in fields_needed if f.key not in answers_collected]
            if not remaining:
                break

            question = self._build_question(context, remaining, round_no)

            history.append({"role": "assistant", "content": question})

            try:
                if self._ask_fn is not None:
                    user_input = self._ask_fn(question).strip()
                else:
                    print(f"\nAssistant: {question}")
                    user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                logger.warning("Conversation interrupted by user.")
                break

            if not user_input:
                continue

            history.append({"role": "user", "content": user_input})

            parsed = self._parse_response(user_input, remaining)
            for k, v in parsed.items():
                if v is not None:
                    answers_collected[k] = v

        return answers_collected, history

    def _build_question(
        self, context: str, fields: List[FieldRequest], round_no: int
    ) -> str:
        lines: List[str] = []

        if round_no == 0 and context:
            lines.append(context)
            lines.append("")

        if len(fields) == 1:
            f = fields[0]
            lines.append(f"Could you please tell me your {f.label.lower()}?")
            if f.description:
                lines.append(f"({f.description})")
            if f.type == "select" and f.options:
                opts = ", ".join(o.get("label", o.get("value", "")) for o in f.options)
                lines.append(f"Options: {opts}")
        else:
            lines.append("I need a few more details:")
            for f in fields:
                bullet = f"  - {f.label}"
                if f.description:
                    bullet += f" ({f.description})"
                if f.type == "select" and f.options:
                    opts = ", ".join(o.get("label", o.get("value", "")) for o in f.options)
                    bullet += f" [options: {opts}]"
                lines.append(bullet)

        return "\n".join(lines)

    def _parse_response(
        self, user_input: str, fields: List[FieldRequest]
    ) -> Dict[str, Any]:
        field_type_map = {f.key: f.type for f in fields}
        fields_description = "\n".join(
            f"- key: {f.key}, label: {f.label}, type: {f.type}"
            + (
                f", options: {[o.get('value') for o in f.options]}"
                if f.type == "select" and f.options
                else ""
            )
            for f in fields
        )
        prompt = (
            f"Fields to extract:\n{fields_description}\n\n"
            f"User's response: {user_input}"
        )
        try:
            result: _ParsedAnswers = self._parser.invoke(
                [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            # Convert list of _AnswerItem back to dict, coercing types
            return {
                item.key: _coerce(item.value, field_type_map.get(item.key, "text"))
                for item in result.answers
                if item.key and item.value != ""
            }
        except Exception as exc:
            logger.warning("Failed to parse user response: %s", exc)
            return {}
