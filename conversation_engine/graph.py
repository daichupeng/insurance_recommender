"""
Conversation Engine
===================
A LangGraph graph that chats with the user to gather insurance requirements.

Graph topology (per turn):
    START → intent_detect → (off_topic → END)
                          → (on_topic  → assess → chat | END-sufficient)

Nodes:
    intent_detect — Fast LLM check on the latest user message.  Detects whether
                    the user intends to buy life insurance.  Once confirmed the
                    flag persists for all future turns and this node is bypassed.

    assess — Structured-output LLM call that inspects the conversation history,
             extracts/updates the user profile, and decides whether enough
             information is present to run the recommendation engine.

    chat   — LLM turn: replies conversationally, asks for missing fields.

When `assess` decides the profile is sufficient the graph routes to END without
a chat node.  The frontend detects `is_sufficient=true` and independently fires
the /recommend/stream SSE endpoint — the recommendation engine is NOT invoked
here.  This prevents the engine from running twice.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from conversation_engine.state import ConversationState
from schema.models import UserRequirements

load_dotenv()
logger = logging.getLogger(__name__)

_llm = ChatOpenAI(model="gpt-4o", temperature=0.3, api_key=os.getenv("OPENAI_API_KEY"))
_assessor = ChatOpenAI(model="gpt-4o", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))
_intent_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

MAX_TURNS = 10  # safety cap before forcing a recommendation attempt


# ── Structured output for intent detection ────────────────────────────────────

class _IntentResult(BaseModel):
    intends_to_buy: bool = Field(
        description=(
            "True if the user's message expresses any intention, interest, or desire "
            "to buy, get, explore, or learn about purchasing life insurance for themselves "
            "or a family member.  False for everything else."
        )
    )
    off_topic_reply: str = Field(
        default="",
        description=(
            "Only when intends_to_buy is False: a short, friendly reply (1-2 sentences) "
            "that acknowledges the user's message and gently notes that this assistant "
            "specialises in Singapore life insurance.  Empty string when intends_to_buy is True."
        )
    )


_INTENT_SYSTEM = """\
You are a classifier for an insurance advisory chatbot.

Your only job is to decide whether the user's latest message shows any intention,
interest, or desire to purchase or explore life insurance.

Interpret broadly — phrases like "I need coverage", "looking for a plan",
"what policies are there", "protect my family", "how much would it cost" all count.

If the user is asking something completely unrelated to life insurance, set
intends_to_buy=false and write a brief, warm off_topic_reply.
"""


# ── Structured output for sufficiency assessment ───────────────────────────────

class _SufficiencyAssessment(BaseModel):
    is_sufficient: bool = Field(
        description=(
            "True only when ALL required fields below are known and unambiguous. "
            "Required for ALL product types: age or dob, gender, smoker status, "
            "product_type, sum_assured, critical illness coverage. "
            "Required for TERM or ENDOWMENT only: coverage_term (years). "
            "Required for WHOLE LIFE only: premium_term (years the user will pay premiums). "
            "For whole life, coverage_term is NOT required — set it to 99 as a placeholder. "
            "Budget is helpful but NOT required. "
            "Set false even if just one required field is missing or ambiguous."
        )
    )
    missing_fields: List[str] = Field(
        default_factory=list,
        description=(
            "Human-readable names of fields that are still missing or unclear. "
            "For whole life policies, include 'premium term' if unknown; "
            "do NOT include 'coverage term' as a missing field."
        ),
    )
    sufficiency_reason: str = Field(
        default="",
        description="One sentence explaining why the profile is or is not sufficient.",
    )
    updated_profile: UserRequirements = Field(
        description=(
            "The user's insurance profile extracted from the full conversation. "
            "For whole life policies: set premium_term to what the user stated; "
            "set coverage_term=99 (whole-of-life placeholder) if the user has not "
            "given a specific coverage end date."
        ),
    )


# ── System prompts ─────────────────────────────────────────────────────────────

_CHAT_SYSTEM = """\
You are a friendly, knowledgeable insurance consultant for the Singapore market.

Your goal is to gather enough information to run an insurance recommendation engine
that searches comparefirst.sg and computes ROI.

Required information:
  1. Age (or date of birth)
  2. Gender
  3. Smoker status
  4. Insurance type  (term / whole life / endowment)
  5. Desired sum assured (coverage amount in SGD)
  6. For TERM or ENDOWMENT: desired coverage duration (years)
     For WHOLE LIFE: desired premium payment term (how many years they will pay premiums)

Optional but useful:
  - Annual budget / maximum premium
  - Critical illness benefit required?
  - Any other specific requirements

Rules:
- Ask for only ONE or TWO missing pieces per turn — never fire a long questionnaire.
- Be conversational and warm, not robotic.
- For whole life policies, ask for the PREMIUM TERM (e.g. "How many years would you
  like to pay premiums — 10, 15, or 20 years?"), NOT the coverage term.
- For term/endowment policies, ask for the COVERAGE TERM (e.g. "How many years of
  coverage would you like?").
- Once you have all required fields, say something like:
  "Great, I have everything I need. Let me search for policies that match your profile…"
  (The system will trigger the recommendation engine automatically.)
- NEVER make up policy names, prices, or coverage details.
- Keep responses concise — 2–4 sentences unless the user asks for more detail.
"""

_ASSESS_SYSTEM = """\
You are an insurance data completeness checker.

Given a conversation history, decide whether enough information has been collected
to run an automated insurance recommendation engine, and extract the user profile.

Required fields for ALL product types:
  - age (integer) OR dob (DD/MM/YYYY)
  - gender ('M' or 'F')
  - smoker (true/false)
  - product_type ('term', 'whole', or 'endowment')
  - sum_assured (positive integer SGD)

Additional required field — depends on product type:
  - For 'term' or 'endowment': coverage_term (positive integer years the policy covers)
  - For 'whole': premium_term (positive integer years the user will pay premiums).
    Coverage_term is NOT a required field for whole life; set it to 99 as a placeholder.

Budget and critical_illness are helpful but NOT required.

Rules:
- Set is_sufficient=true ONLY when every applicable required field above is present
  and unambiguous. If even one is missing, set is_sufficient=false.
- In missing_fields, list only fields that are actually required and missing.
  For whole life, list 'premium term' if unknown — do NOT list 'coverage term'.
- Extract and update the profile from EVERYTHING the user has said, not just the
  latest message. Do not lose previously stated information.
"""


# ── Helper: build a text summary of the conversation ──────────────────────────

def _history_text(messages: List[dict]) -> str:
    lines = []
    for m in messages:
        role = m.get("role", "unknown").capitalize()
        content = m.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


# ── Node: intent_detect ───────────────────────────────────────────────────────

def intent_detect_node(state: ConversationState) -> dict:
    """Classify the latest user message.  Short-circuits once intent_confirmed=True."""
    # Once confirmed, stay confirmed — never re-classify
    if state.get("intent_confirmed"):
        return {}

    messages = state.get("messages", [])

    # Find the latest user message
    latest_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            latest_user = m.get("content", "")
            break

    if not latest_user:
        return {"intent_confirmed": False}

    try:
        detector = _intent_llm.with_structured_output(_IntentResult)
        result: _IntentResult = detector.invoke([
            SystemMessage(content=_INTENT_SYSTEM),
            HumanMessage(content=latest_user),
        ])
        logger.info("[ConversationEngine] intent: intends_to_buy=%s", result.intends_to_buy)
    except Exception as exc:
        logger.error("[ConversationEngine] intent_detect_node error: %s", exc)
        # On failure, assume off-topic to avoid spamming downstream nodes
        return {
            "intent_confirmed": False,
            "messages": [{"role": "assistant", "content": "Sorry, I had a hiccup. Could you repeat that?"}],
        }

    if result.intends_to_buy:
        return {"intent_confirmed": True}

    reply = result.off_topic_reply or (
        "I specialise in Singapore life insurance. "
        "Let me know if you'd like help finding a policy!"
    )
    return {
        "intent_confirmed": False,
        "messages": [{"role": "assistant", "content": reply}],
    }


# ── Node: chat ─────────────────────────────────────────────────────────────────

def chat_node(state: ConversationState) -> dict:
    """Generate the assistant's next conversational reply."""
    messages = state.get("messages", [])
    profile = state.get("user_profile")
    missing = state.get("missing_fields", [])

    # Build the LLM message list from history
    lc_messages = [SystemMessage(content=_CHAT_SYSTEM)]
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "user":
            lc_messages.append(HumanMessage(content=content))
        else:
            from langchain_core.messages import AIMessage
            lc_messages.append(AIMessage(content=content))

    # Inject a hidden context note so the LLM knows what's still missing
    if missing:
        context = (
            f"\n\n[Internal note — not visible to user: "
            f"Still missing: {', '.join(missing)}. "
            f"Ask about the most important missing item next.]"
        )
        lc_messages[-1] = lc_messages[-1].__class__(
            content=lc_messages[-1].content + context
        )

    try:
        response = _llm.invoke(lc_messages)
        reply = getattr(response, "content", "").strip()
    except Exception as exc:
        logger.error("[ConversationEngine] chat_node LLM error: %s", exc)
        reply = "I'm having trouble connecting right now. Could you please repeat that?"

    assistant_msg = {"role": "assistant", "content": reply}
    return {
        "messages": [assistant_msg],
        "turn_count": state.get("turn_count", 0) + 1,
    }


# ── Node: assess ──────────────────────────────────────────────────────────────

def assess_node(state: ConversationState) -> dict:
    """Assess whether enough information has been collected."""
    messages = state.get("messages", [])
    profile = state.get("user_profile")

    profile_text = profile.to_text() if profile else "(none yet)"
    history = _history_text(messages)

    prompt = (
        f"Conversation so far:\n{history}\n\n"
        f"Current extracted profile:\n{profile_text}\n\n"
        "Assess completeness and extract the updated profile."
    )

    try:
        assessor = _assessor.with_structured_output(_SufficiencyAssessment)
        result: _SufficiencyAssessment = assessor.invoke([
            SystemMessage(content=_ASSESS_SYSTEM),
            HumanMessage(content=prompt),
        ])
        logger.info(
            "[ConversationEngine] assess: sufficient=%s missing=%s",
            result.is_sufficient, result.missing_fields,
        )
        return {
            "user_profile": result.updated_profile,
            "is_sufficient": result.is_sufficient,
            "missing_fields": result.missing_fields,
            "sufficiency_reason": result.sufficiency_reason,
        }
    except Exception as exc:
        logger.error("[ConversationEngine] assess_node error: %s", exc)
        return {
            "is_sufficient": False,
            "missing_fields": ["unknown — assessment failed"],
            "sufficiency_reason": str(exc),
        }


# ── Routing ───────────────────────────────────────────────────────────────────

def _route_after_intent(state: ConversationState) -> str:
    """Skip profiling when the user hasn't expressed intent to buy."""
    if state.get("intent_confirmed"):
        return "assess"
    return "end"


def _route_after_assess(state: ConversationState) -> str:
    """
    If the profile is sufficient (or max turns hit), skip the chat node and go
    straight to END.  The frontend detects is_sufficient=true and fires the
    /recommend/stream SSE itself — no server-side recommendation call here.
    """
    turn_count = state.get("turn_count", 0)
    if state.get("is_sufficient"):
        return "end"
    if turn_count >= MAX_TURNS:
        logger.warning("[ConversationEngine] Max turns reached; marking sufficient to unblock frontend.")
        return "end"
    return "chat"


# ── Graph assembly ─────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    g = StateGraph(ConversationState)

    g.add_node("intent_detect", intent_detect_node)
    g.add_node("assess", assess_node)
    g.add_node("chat",   chat_node)

    # Turn 1+: START → intent_detect → (off-topic → END | on-topic → assess → chat | END)
    g.add_edge(START, "intent_detect")
    g.add_conditional_edges("intent_detect", _route_after_intent, {
        "assess": "assess",
        "end":    END,
    })
    g.add_conditional_edges("assess", _route_after_assess, {
        "chat": "chat",
        "end":  END,
    })
    g.add_edge("chat", END)

    return g.compile()


app = build_graph()
