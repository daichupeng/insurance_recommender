"""
Insurance Recommendation Workflow
==================================
A LangGraph StateGraph with four sequential nodes:

  1. requirement_analysis  — Parses the user's free-text request into a
                             structured UserRequirements object.

  2. policy_fetcher        — Crawls comparefirst.sg with the extracted params,
                             downloads missing policy PDFs, converts them to
                             Markdown, and embeds them in the RAG index.

  3. roi_calculator        — Computes IRR/ROI for every fetched policy and
                             stores it back in state.

  4. key_info_retriever    — For each policy, runs focused retrieve→review→refine
                             loops to collect qualitative coverage details
                             (death, CI, disability, perks).

START → requirement_analysis → policy_fetcher → roi_calculator → key_info_retriever → END
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

from recommendation_engine.state import AgentState
from recommendation_engine.subagents.policy_fetcher import PolicyFetcher
from recommendation_engine.subagents.key_info_retriever import KeyInfoRetriever
from schema.models import UserRequirements
from tools.policy_tools import load_policy_document
from tools.calculator import life_insurance_roi

load_dotenv()
logger = logging.getLogger(__name__)

_llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

# ── Component instances ────────────────────────────────────────────────────────

_policy_fetcher = PolicyFetcher(count=3)
_key_info_retriever = KeyInfoRetriever(retrieval="document")


# ── Node 1: Requirement Analysis ───────────────────────────────────────────────

def requirement_analysis_node(state: AgentState) -> dict:
    """Parse free-text user input into a structured UserRequirements object."""
    messages = state.get("messages", [])
    user_input = ""
    if messages:
        last = messages[-1]
        user_input = last.get("content", "") if isinstance(last, dict) else getattr(last, "content", "")

    if not user_input:
        logger.warning("[Workflow] No user input found in messages.")
        return {"user_requirements": UserRequirements(), "messages": messages}

    extractor = _llm.with_structured_output(UserRequirements)
    prompt = (
        "You are an insurance requirements analyst for the Singapore market.\n\n"
        "Extract structured insurance requirements from the user's message.\n\n"
        "Rules:\n"
        "- product_type: 'term', 'whole', or 'endowment'. Default 'term'.\n"
        "- dob: DD/MM/YYYY if stated; derive from age if given.\n"
        "- age: integer years.\n"
        "- gender: 'M' or 'F'.\n"
        "- smoker: true only if explicitly stated.\n"
        "- critical_illness: true if CI/critical illness mentioned.\n"
        "- sum_assured: SGD integer. Default 500000.\n"
        "- coverage_term: years. Default 20.\n"
        "- premium_term: years. Default 20.\n"
        "- budget_annual: max annual premium SGD if mentioned.\n"
        "- requirements: list of any other stated requirements.\n"
        "- raw_text: the original user message verbatim.\n\n"
        f"User message:\n{user_input}"
    )
    try:
        requirements: UserRequirements = extractor.invoke([SystemMessage(content=prompt)])
        requirements.raw_text = user_input
        logger.info("[Workflow] Extracted requirements: %s", requirements.model_dump())
    except Exception as exc:
        logger.error("[Workflow] Requirement extraction failed: %s", exc)
        requirements = UserRequirements(raw_text=user_input)

    return {"user_requirements": requirements}


# ── Node 2: Policy Fetcher ─────────────────────────────────────────────────────

def policy_fetcher_node(state: AgentState) -> dict:
    """Crawl comparefirst.sg, download PDFs, convert to MD, embed in RAG."""
    requirements = state.get("user_requirements")
    if not requirements:
        logger.warning("[Workflow] No requirements; skipping policy fetch.")
        return {"crawled_policies": [], "policies": []}

    logger.info("[Workflow] Fetching policies …")
    crawled = _policy_fetcher.fetch(requirements)

    # Build Policy objects with loaded Markdown documents
    from schema.models import Policy
    policies = []
    for p in crawled:
        policy_name = p.get("policy_name", "")
        doc = load_policy_document(policy_name)
        policy = Policy(
            policy_name=policy_name,
            insurer=p.get("insurer", ""),
            basic_info=p,
            policy_document=doc,
            return_rate=p.get("return_rate", 0.0),
        )
        policies.append(policy)

    logger.info("[Workflow] %d policies fetched, %d with documents.",
                len(policies), sum(1 for p in policies if p.policy_document))
    return {"crawled_policies": crawled, "policies": policies}


# ── Node 3: ROI Calculator ─────────────────────────────────────────────────────

def roi_calculator_node(state: AgentState) -> dict:
    """Compute and store IRR/ROI for every fetched policy."""
    policies = state.get("policies", [])
    requirements = state.get("user_requirements") or UserRequirements()

    try:
        age = requirements.age or (2026 - int(requirements.dob.split("/")[-1])) if requirements.dob else 35
    except Exception:
        age = 35
    gender = "male" if (requirements.gender or "M").upper() == "M" else "female"
    ptype = requirements.product_type
    coverage_term = requirements.coverage_term

    roi_results: dict = {}
    for policy in policies:
        policy_name = policy.policy_name
        basic = policy.basic_info

        if policy.return_rate and policy.return_rate != 0.0:
            # Already computed during fetch
            roi_results[policy_name] = policy.return_rate
            continue

        try:
            import re
            annual_premium_str = basic.get("annual_premium", "0")
            annual_premium = float(re.sub(r"[^0-9.]", "", annual_premium_str) or "0")
            premium_term_str = basic.get("premium_term_years", str(coverage_term))
            pterm_match = re.search(r"\d+", premium_term_str)
            premium_term = int(pterm_match.group()) if pterm_match else coverage_term

            roi = life_insurance_roi(
                insurance_type=ptype,
                annual_premium=annual_premium,
                premium_term=premium_term,
                age=age,
                gender=gender,
                sum_assured=float(requirements.sum_assured),
                coverage_term=coverage_term,
            )
            roi_results[policy_name] = roi
            policy.return_rate = roi
        except Exception as exc:
            logger.warning("[Workflow] ROI calc failed for %s: %s", policy_name, exc)
            roi_results[policy_name] = 0.0

    logger.info("[Workflow] ROI computed for %d policies.", len(roi_results))
    return {"roi_results": roi_results, "policies": policies}


# ── Node 4: Claim Simulator ────────────────────────────────────────────────────

def key_info_node(state: AgentState) -> dict:
    """Retrieve qualitative key info (death, CI, disability, perks) for each policy."""
    policies = state.get("policies", [])
    if not policies:
        return {"key_info_results": {}, "policies": []}

    key_info_results: dict = {}

    for policy in policies:
        policy_name = policy.policy_name
        policy_document = policy.policy_document

        if not policy_document:
            logger.info("[Workflow] Skipping '%s' — no policy document available.", policy_name)
            continue

        logger.info("[Workflow] Retrieving key info for '%s'", policy_name)
        results = _key_info_retriever.retrieve(
            policy_name=policy_name,
            policy_document=policy_document,
        )
        key_info_results[policy_name] = results

    logger.info("[Workflow] Key info retrieved for %d/%d policies.",
                len(key_info_results), len(policies))
    return {"key_info_results": key_info_results, "policies": policies}


# ── Graph assembly ─────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("requirement_analysis", requirement_analysis_node)
    workflow.add_node("policy_fetcher",        policy_fetcher_node)
    workflow.add_node("roi_calculator",        roi_calculator_node)
    workflow.add_node("key_info_retriever",    key_info_node)

    workflow.add_edge(START,                  "requirement_analysis")
    workflow.add_edge("requirement_analysis", "policy_fetcher")
    workflow.add_edge("policy_fetcher",       "roi_calculator")
    workflow.add_edge("roi_calculator",       "key_info_retriever")
    workflow.add_edge("key_info_retriever",   END)

    return workflow.compile()


app = build_graph()
