from __future__ import annotations

import dataclasses
import logging
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from comparison_engine.state import ComparisonState, ComparisonTask
from db.policy_cache import init_db
from comparison_engine.subagents.conversation import Conversation, FieldRequest
from comparison_engine.subagents.financial_simulator import FinancialSimulator, SimulatorError
from comparison_engine.subagents.qualitative_analyzer import (
    AnalyzerError,
    PolicyAnalysisResult,
    QualitativeAnalyzer,
)
from recommendation_engine.subagents.key_info_retriever import KeyInfoRetriever
from recommendation_engine.subagents.scenario_coder import codebank_path
from schema.models import UserRequirements

load_dotenv()

logger = logging.getLogger(__name__)

MAX_PLANNER_ITERATIONS = 20

_llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

# ─── Pydantic models for plan output ─────────────────────────────────────────
# Must use strict nested models — OpenAI structured output requires
# additionalProperties=false on all objects, which Dict[str, Any] violates.

class _FieldSpec(BaseModel):
    key: str = Field(description="Field key identifier")
    label: str = Field(description="Human-readable label")
    type: str = Field(description="Field type: number, integer, boolean, text, or select")
    description: str = Field(default="", description="Optional description of the field")
    default: str = Field(default="", description="Default value as string. Empty string means no default.")

class _PlannedTask(BaseModel):
    type: str = Field(
        description="Task type: build_simulator, run_simulator, evaluate_qualitative, ask_user, or finalize"
    )
    policy_name: str = Field(
        default="",
        description="Policy name. Required for build_simulator, run_simulator, evaluate_qualitative. Empty string for ask_user and finalize."
    )
    fields: List[_FieldSpec] = Field(
        default_factory=list,
        description="For ask_user tasks only: list of field specs to collect from the user. Empty list for all other task types."
    )

class _TaskPlan(BaseModel):
    task_list: List[_PlannedTask] = Field(
        description="Ordered list of tasks to complete the policy comparison."
    )


# ─── Prompt templates ────────────────────────────────────────────────────────

_PLAN_SYSTEM = """You are an insurance comparison orchestrator powering a deep-personalization recommendation engine. Your job is to create an ordered task list to compare insurance policies for a user.

Available task types:
"ask_user"            (policy_name=null): Ask the user for specific profiling data. Set the result field to a list of field spec dicts, each with keys: key, label, type, description, default.
"build_simulator"     (policy_name required): Build AND run the financial simulator for a policy that has no simulator file yet.
"run_simulator"       (policy_name required): Only run the simulator — use this when the simulator file already exists.
"evaluate_qualitative" (policy_name required): Run qualitative suitability analysis for a policy.
"finalize"            (policy_name=null): Trigger final synthesis and recommendation. Always the last task.

Rules & Execution Sequence:

PHASE 1: DEEP PROFILING (Strict Prerequisite)
Before running any simulations or evaluations, evaluate the user's provided profile. A generic profile is insufficient. You MUST generate an "ask_user" task if the profile lacks specific data required for deep personalization, including but not limited to:
Detailed health status and family medical history.
Lifestyle traits, risk appetite, and financial constraints.
User-specific assumptions required for the simulator (e.g., expected retirement age, assumed claim probability, assumed mortality/death year).

PHASE 2: QUANTITATIVE & QUALITATIVE ANALYSIS
Only when the deep profile is sufficient, schedule the analysis tasks:
If simulator_built[policy] is true, use "run_simulator". Never use "build_simulator" for that policy.
If qualitative_done[policy] is true, skip "evaluate_qualitative" for that policy.
Note: If new "ask_user" data was just gathered, you must schedule "run_simulator" and/or "evaluate_qualitative" to process the new specific data, even if generic versions were run previously.

PHASE 3: SYNTHESIS
Always end the task list with a "finalize" task.
TASK CONSTRAINTS
Never repeat a task that is already done or failed, unless executing Phase 2 tasks with newly acquired Phase 1 user data.
Set status="pending" and result=null for all tasks, EXCEPT "ask_user" tasks where result holds the field specs.
Do not add redundant or speculative tasks outside the defined workflow.
"""

_SYNTHESIS_SYSTEM = """You are an insurance advisor delivering a final comparison and recommendation to a Singapore consumer.

Write a structured recommendation covering:
1. Executive Summary (2 sentences).
2. Financial Comparison: for each policy, list the key simulated outputs (e.g., death benefit, CI benefit) in a readable format. Note any policies where simulation was skipped due to errors.
3. Qualitative Comparison: for each policy, include its suitability score (X/5), who it suits, who it doesn't suit, and a 2-3 sentence assessment.
4. Final Recommendation: state clearly which policy best fits this user and the top 2-3 reasons why.
5. Caveats (if any): note skipped policies and any information that could not be verified.

Guidelines:
- Write for a non-expert Singapore consumer. Use SGD currency.
- Be direct — avoid hedging language.
- Total length: under 700 words.
- Do not use markdown headers — use plain numbered sections.
"""


# ─── Planner class ────────────────────────────────────────────────────────────

class Planner:
    """Top-level orchestrator for the insurance comparison engine.

    Manages the LangGraph planner loop: audit → plan → execute (loop) → synthesize.
    Owns the conversation history and coordinates all subagents.

    Args:
        ask_fn: Optional callable ``(question: str) -> str`` forwarded to
            ``Conversation``.  When None the conversation falls back to stdin
            (CLI mode).
    """

    def __init__(self, ask_fn=None) -> None:
        init_db()  # ensure SQLite tables exist before any DB reads
        self._financial = FinancialSimulator()
        self._qualitative = QualitativeAnalyzer()
        self._conversation = Conversation(ask_fn=ask_fn)
        self._planner_llm = _llm.with_structured_output(_TaskPlan)
        self.app = _build_graph(self)

    def run(
        self,
        policy_names: List[str],
        user_requirements: UserRequirements,
    ) -> str:
        """Run the full comparison pipeline for the given policies.

        Args:
            policy_names: Pre-selected list of policy names to compare.
            user_requirements: User's profile and coverage requirements.

        Returns:
            Final recommendation text.
        """
        initial: ComparisonState = {
            "policy_names": policy_names,
            "user_requirements": user_requirements,
            "conversation_history": [],
            "task_list": [],
            "simulator_built": {},
            "qualitative_done": {},
            "simulation_results": {},
            "qualitative_results": {},
            "error_log": {},
            "final_recommendation": None,
            "planner_iterations": 0,
        }
        final = self.app.invoke(
            initial,
            {"recursion_limit": MAX_PLANNER_ITERATIONS * 3 + 10},
        )
        return final.get("final_recommendation") or "(no recommendation generated)"


# ─── Graph nodes ──────────────────────────────────────────────────────────────

def _audit_node(state: ComparisonState) -> dict:
    """Pre-populate status flags from filesystem and DB. No LLM calls.

    simulator_built: True if the codebank .py file already exists on disk.
    qualitative_done: True only if a scored PolicyAnalysisResult is already in
        qualitative_results for this session. NOT set from the key_info DB cache,
        because the suitability scoring LLM call still needs to run each session
        (though the underlying retrieval will be a fast cache hit).
    """
    simulator_built: Dict[str, bool] = {}
    qualitative_done: Dict[str, bool] = {}
    existing_qualitative = state.get("qualitative_results", {})

    for policy_name in state["policy_names"]:
        simulator_built[policy_name] = codebank_path(policy_name).exists()
        # Only mark done if already scored in this session
        qualitative_done[policy_name] = policy_name in existing_qualitative

        logger.info(
            "Audit: '%s' — simulator_built=%s, qualitative_done=%s, key_info_cached=%s",
            policy_name,
            simulator_built[policy_name],
            qualitative_done[policy_name],
            KeyInfoRetriever._load_from_db(policy_name) is not None,
        )

    return {
        "simulator_built": simulator_built,
        "qualitative_done": qualitative_done,
    }


def _make_plan_node(planner: Planner):
    def _plan_node(state: ComparisonState) -> dict:
        """LLM drafts or revises the ordered task list."""
        policy_names = state["policy_names"]
        user_req = state["user_requirements"]
        simulator_built = state.get("simulator_built", {})
        qualitative_done = state.get("qualitative_done", {})
        task_list = state.get("task_list", [])
        error_log = state.get("error_log", {})
        history = state.get("conversation_history", [])

        # Summarize completed/failed tasks for the LLM
        done_failed = [t for t in task_list if t["status"] in ("done", "failed")]
        done_summary_lines = []
        for t in done_failed:
            label = t["policy_name"] or "(general)"
            done_summary_lines.append(f"  [{t['status'].upper()}] {t['type']} — {label}")
        done_summary = "\n".join(done_summary_lines) or "  (none yet)"

        # Per-policy status table
        status_lines = []
        for p in policy_names:
            status_lines.append(
                f"  {p}: simulator_built={simulator_built.get(p, False)}, "
                f"qualitative_done={qualitative_done.get(p, False)}"
            )
        status_text = "\n".join(status_lines)

        # Recent conversation context (last 3 turns)
        recent_history = history[-6:] if len(history) > 6 else history
        history_text = "\n".join(
            f"  {h['role'].upper()}: {h['content']}" for h in recent_history
        ) or "  (no conversation yet)"

        error_text = (
            "\n".join(f"  {p}: {msg}" for p, msg in error_log.items())
            if error_log else "  (none)"
        )

        prompt = (
            f"User requirements:\n{user_req.to_text()}\n\n"
            f"Policies to compare:\n" + "\n".join(f"  - {p}" for p in policy_names) + "\n\n"
            f"Pre-computed status:\n{status_text}\n\n"
            f"Tasks already completed or failed:\n{done_summary}\n\n"
            f"Known errors:\n{error_text}\n\n"
            f"Recent conversation:\n{history_text}\n\n"
            "Create the next ordered task list to complete the comparison. "
            "Include only pending work — do not re-include done or failed tasks in your output. "
            "The executor will prepend the done/failed tasks automatically."
        )

        try:
            plan: _TaskPlan = planner._planner_llm.invoke(
                [SystemMessage(content=_PLAN_SYSTEM), HumanMessage(content=prompt)]
            )
            new_tasks = plan.task_list
        except Exception as exc:
            logger.error("plan_node: LLM plan failed: %s", exc)
            new_tasks = []

        # Merge: keep completed/failed history, append new pending tasks.
        # For ask_user tasks, store field specs in result so execute_node can read them.
        preserved = [t for t in task_list if t["status"] in ("done", "failed")]
        merged: List[ComparisonTask] = preserved + [
            ComparisonTask(
                type=t.type,
                policy_name=t.policy_name or None,  # normalise empty string back to None
                status="pending",
                result=[f.model_dump() for f in t.fields] if t.type == "ask_user" and t.fields else None,
            )
            for t in new_tasks
        ]

        return {
            "task_list": merged,
            "planner_iterations": state["planner_iterations"] + 1,
        }

    return _plan_node


def _make_execute_node(planner: Planner):
    def _execute_node(state: ComparisonState) -> dict:
        """Execute the first pending task from the task list."""
        task_list = list(state["task_list"])

        # Find first pending task
        pending_idx = next(
            (i for i, t in enumerate(task_list) if t["status"] == "pending"), None
        )
        if pending_idx is None:
            logger.info("execute_node: no pending tasks found.")
            return {}

        # Work on a mutable copy of the task
        task = dict(task_list[pending_idx])
        task["status"] = "running"
        task_list[pending_idx] = ComparisonTask(**task)

        task_type = task["type"]
        policy_name: Optional[str] = task.get("policy_name")

        # Mutable state copies for updates
        simulation_results = dict(state.get("simulation_results", {}))
        qualitative_results = dict(state.get("qualitative_results", {}))
        simulator_built = dict(state.get("simulator_built", {}))
        qualitative_done = dict(state.get("qualitative_done", {}))
        error_log = dict(state.get("error_log", {}))
        user_req: UserRequirements = state["user_requirements"]
        updated_history = list(state.get("conversation_history", []))

        logger.info("execute_node: executing task type='%s' policy='%s'", task_type, policy_name)

        if task_type in ("build_simulator", "run_simulator"):
            assert policy_name, f"Task {task_type} requires a policy_name"
            context = (
                f"To simulate the financial outcomes for '{policy_name}', "
                "I need a few inputs specific to this policy's calculation model."
            )
            # Closure to capture history side-effects from Conversation.ask()
            history_ref: List[List[dict]] = [updated_history]

            def ask_fn(fields: List[dict]) -> Dict[str, Any]:
                field_requests = [
                    FieldRequest(
                        key=f.get("key", ""),
                        label=f.get("label", f.get("key", "")),
                        type=f.get("type", "text"),
                        options=f.get("options", []),
                        description=f.get("description", ""),
                        default=f.get("default"),
                    )
                    for f in fields
                ]
                answers, new_hist = planner._conversation.ask(context, field_requests, history_ref[0])
                history_ref[0] = new_hist
                return answers

            try:
                result = planner._financial.process(policy_name, user_req, ask_fn)
                simulation_results[policy_name] = result
                simulator_built[policy_name] = True
                task["status"] = "done"
                task["result"] = result
                updated_history = history_ref[0]
            except SimulatorError as exc:
                logger.warning("execute_node: SimulatorError for '%s': %s", policy_name, exc)
                error_log[policy_name] = str(exc)
                task["status"] = "failed"
                updated_history = history_ref[0]

        elif task_type == "evaluate_qualitative":
            assert policy_name, "Task evaluate_qualitative requires a policy_name"
            try:
                result: PolicyAnalysisResult = planner._qualitative.analyze(policy_name, user_req)
                qualitative_results[policy_name] = dataclasses.asdict(result)
                qualitative_done[policy_name] = True
                task["status"] = "done"
                task["result"] = qualitative_results[policy_name]
            except AnalyzerError as exc:
                logger.warning("execute_node: AnalyzerError for '%s': %s", policy_name, exc)
                error_log[policy_name] = str(exc)
                task["status"] = "failed"

        elif task_type == "ask_user":
            # task["result"] holds the field specs inserted by the planner
            raw_fields = task.get("result") or []
            field_requests = [
                FieldRequest(
                    key=f.get("key", ""),
                    label=f.get("label", f.get("key", "")),
                    type=f.get("type", "text"),
                    options=f.get("options", []),
                    description=f.get("description", ""),
                    default=f.get("default"),
                )
                for f in raw_fields
                if isinstance(f, dict) and f.get("key")
            ]
            context = (
                "We are comparing the following policies: "
                + ", ".join(state["policy_names"])
                + ". To provide a more accurate comparison, I need a few more details."
            )
            answers, updated_history = planner._conversation.ask(
                context, field_requests, updated_history
            )
            # Merge answers back into user_requirements
            if answers:
                user_req = user_req.model_copy(update=answers)
            task["status"] = "done"
            task["result"] = answers

        elif task_type == "finalize":
            task["status"] = "done"

        else:
            logger.warning("execute_node: unknown task type '%s'; marking failed.", task_type)
            task["status"] = "failed"

        task_list[pending_idx] = ComparisonTask(**task)

        return {
            "task_list": task_list,
            "simulation_results": simulation_results,
            "qualitative_results": qualitative_results,
            "simulator_built": simulator_built,
            "qualitative_done": qualitative_done,
            "error_log": error_log,
            "user_requirements": user_req,
            "conversation_history": updated_history,
        }

    return _execute_node


def _synthesize_node(state: ComparisonState) -> dict:
    """Generate final recommendation text from all accumulated results."""
    policy_names = state["policy_names"]
    user_req = state["user_requirements"]
    simulation_results = state.get("simulation_results", {})
    qualitative_results = state.get("qualitative_results", {})
    error_log = state.get("error_log", {})
    history = state.get("conversation_history", [])

    # Build financial summary
    financial_lines = []
    for p in policy_names:
        if p in simulation_results:
            outputs = simulation_results[p]
            kv = "; ".join(f"{k}: {v}" for k, v in outputs.items() if not k.startswith("_"))
            financial_lines.append(f"  {p}:\n    {kv}")
        elif p in error_log:
            financial_lines.append(f"  {p}: [SKIPPED — {error_log[p]}]")
        else:
            financial_lines.append(f"  {p}: [no simulation result]")
    financial_text = "\n".join(financial_lines) or "  (none)"

    # Build qualitative summary
    qualitative_lines = []
    for p in policy_names:
        if p in qualitative_results:
            q = qualitative_results[p]
            suited = ", ".join(q.get("suited_for", []))
            not_suited = ", ".join(q.get("not_suited_for", []))
            pros = "; ".join(q.get("pros", []))
            cons = "; ".join(q.get("cons", []))
            qualitative_lines.append(
                f"  {p}:\n"
                f"    Score: {q.get('score', 'N/A')}/5 — {q.get('score_rationale', '')}\n"
                f"    Suited for: {suited or 'N/A'}\n"
                f"    Not suited for: {not_suited or 'N/A'}\n"
                f"    Pros: {pros or 'N/A'}\n"
                f"    Cons: {cons or 'N/A'}\n"
                f"    Summary: {q.get('summary', '')}"
            )
        elif p in error_log:
            qualitative_lines.append(f"  {p}: [SKIPPED — {error_log[p]}]")
        else:
            qualitative_lines.append(f"  {p}: [no qualitative result]")
    qualitative_text = "\n".join(qualitative_lines) or "  (none)"

    # Recent conversation context (last 5 turns)
    recent_history = history[-10:] if len(history) > 10 else history
    history_text = "\n".join(
        f"  {h['role'].upper()}: {h['content']}" for h in recent_history
    ) or "  (no conversation)"

    error_text = (
        "\n".join(f"  {p}: {msg}" for p, msg in error_log.items()) if error_log else "  (none)"
    )

    prompt = (
        f"User requirements:\n{user_req.to_text()}\n\n"
        f"Policies compared:\n" + "\n".join(f"  - {p}" for p in policy_names) + "\n\n"
        f"Financial simulation results:\n{financial_text}\n\n"
        f"Qualitative analysis results:\n{qualitative_text}\n\n"
        f"Skipped policies / errors:\n{error_text}\n\n"
        f"Conversation context:\n{history_text}\n\n"
        "Write the final structured recommendation."
    )

    try:
        response = _llm.invoke(
            [SystemMessage(content=_SYNTHESIS_SYSTEM), HumanMessage(content=prompt)]
        )
        recommendation = response.content
    except Exception as exc:
        logger.error("synthesize_node: LLM call failed: %s", exc)
        recommendation = f"(Synthesis failed: {exc})"

    return {"final_recommendation": recommendation}


# ─── Routing ──────────────────────────────────────────────────────────────────

def _route_after_execute(state: ComparisonState) -> str:
    if state["planner_iterations"] >= MAX_PLANNER_ITERATIONS:
        logger.warning("Max planner iterations reached; forcing synthesis.")
        return "synthesize"

    task_list = state.get("task_list", [])

    # If the finalize task just completed, synthesize
    for task in task_list:
        if task["type"] == "finalize" and task["status"] == "done":
            return "synthesize"

    # If there are still pending tasks, re-plan (allows plan to adapt after failures)
    if any(t["status"] == "pending" for t in task_list):
        return "plan"

    # All tasks done/failed and no finalize yet → force synthesis
    return "synthesize"


# ─── Graph assembly ───────────────────────────────────────────────────────────

def _build_graph(planner: Planner):
    graph = StateGraph(ComparisonState)

    graph.add_node("audit", _audit_node)
    graph.add_node("plan", _make_plan_node(planner))
    graph.add_node("execute", _make_execute_node(planner))
    graph.add_node("synthesize", _synthesize_node)

    graph.add_edge(START, "audit")
    graph.add_edge("audit", "plan")
    graph.add_edge("plan", "execute")
    graph.add_conditional_edges(
        "execute",
        _route_after_execute,
        {"plan": "plan", "synthesize": "synthesize"},
    )
    graph.add_edge("synthesize", END)

    return graph.compile()
