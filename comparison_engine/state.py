from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from typing_extensions import TypedDict

from schema.models import UserRequirements


class ComparisonTask(TypedDict):
    type: Literal[
        "build_simulator",
        "run_simulator",
        "evaluate_qualitative",
        "ask_user",
        "finalize",
    ]
    policy_name: Optional[str]  # None only for "ask_user" and "finalize"
    status: Literal["pending", "running", "done", "failed"]
    result: Any  # populated by executor on completion; for ask_user, holds field specs as input


class ComparisonState(TypedDict):
    # ── Inputs ──────────────────────────────────────────────────────────────
    policy_names: List[str]
    user_requirements: UserRequirements

    # ── Planner-owned conversation ───────────────────────────────────────────
    # Each entry: {"role": "assistant" | "user", "content": str}
    conversation_history: List[dict]

    # ── Task plan ────────────────────────────────────────────────────────────
    task_list: List[ComparisonTask]

    # ── Per-policy status flags (pre-populated by audit_node) ────────────────
    simulator_built: Dict[str, bool]
    qualitative_done: Dict[str, bool]

    # ── Per-policy accumulated results ───────────────────────────────────────
    simulation_results: Dict[str, Any]   # policy_name → run_simulator output dict
    qualitative_results: Dict[str, Any]  # policy_name → dataclasses.asdict(PolicyAnalysisResult)

    # ── Error tracking ────────────────────────────────────────────────────────
    error_log: Dict[str, str]  # policy_name → error message for skipped policies

    # ── Final output ─────────────────────────────────────────────────────────
    final_recommendation: Optional[str]

    # ── Loop guard ────────────────────────────────────────────────────────────
    planner_iterations: int
