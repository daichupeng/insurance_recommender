"""
Scenario coder agent — three-stage LangGraph pipeline.

Graph:  extract_logic → code → validate → (debug ↺ code | END)

Stage 1 — extract_logic
    Reads all ClaimRetrievalResult contexts for death, critical illness, and
    TPD scenarios and produces a structured LogicSpec JSON:
      - payout formulae and calculation rules per scenario
      - all lookup tables / factor tables (inlined values)
      - required user inputs with types, defaults, and valid-value constraints
        (e.g. "return_rate: only 3% or 4.25% are available")
      - known unknowns (what the document did not reveal)

Stage 2 — code
    Receives the LogicSpec and writes a self-contained Python simulator that
    exposes the INPUT_SCHEMA / OUTPUT_SCHEMA / simulate() contract consumed
    by the frontend. On debug iterations, also receives the validation error
    and the prior broken code.

Stage 3 — validate
    Compiles and probes the generated file in a subprocess. Routes to END on
    success or back to *code* on failure (bounded by max_iters).

Generated files are saved to ``new_insurance_codebank/<policy>.py`` and reused
on subsequent runs unless ``force=True``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from recommendation_engine.subagents.claim_info_retriever import ClaimRetrievalResult

logger = logging.getLogger(__name__)
load_dotenv()

_llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

_PROJECT_ROOT = Path(__file__).parent.parent.parent  # agent/subagents/../../ = project root
_CODEBANK_DIR = _PROJECT_ROOT / "new_insurance_codebank"
_CODEBANK_DIR.mkdir(exist_ok=True)

MAX_DEBUG_ITERS = 4


# ── State ──────────────────────────────────────────────────────────────────────

class CoderState(TypedDict):
    policy_name: str
    retrieval_results: List[dict]   # ClaimRetrievalResult serialised as .as_text()
    logic_spec: dict                # output of extract_logic node
    code: str                       # latest generated Python source
    validation_error: str           # empty string = no error
    iterations: int                 # debug-loop counter


# ── Helpers ────────────────────────────────────────────────────────────────────

def _safe_filename(policy_name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", policy_name or "").strip("_")
    return cleaned or "policy"


def codebank_path(policy_name: str) -> Path:
    return _CODEBANK_DIR / f"{_safe_filename(policy_name)}.py"


def _strip_code_fence(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:python)?\n?", "", s)
        s = re.sub(r"\n?```$", "", s)
    return s.strip()


# ── Prompts ────────────────────────────────────────────────────────────────────

_LOGIC_EXTRACTION_SYSTEM = """\
You are an insurance systems architect and policy analyst. Your job is to translate unstructured policy documents into a strict, programmatic calculation specification (LogicSpec JSON).

You will receive retrieved policy-document contexts for up to three claim scenarios: Death Benefit, Critical Illness (CI), and Total & Permanent Disability (TPD). 

Extract a precise, self-contained LogicSpec JSON that an automated coding agent can immediately implement into clean Python functions without guessing or parsing text blocks.

Output ONLY a JSON object — no prose, no markdown fences — using the exact schema below.

### CRITICAL TRANSFORMATION RULES:
1. ATOMIC COMPONENTS: Break down the total benefit into explicit, sequential components (e.g., Base Guarantee, Reversionary Bonus, Terminal Bonus, Deductions).
2. EXECUTION GRAPH (DAG): Order the components sequentially. Every variable in a component's formula must either be a declared input or the output of a preceding component step.
3. PROGRAMMATIC LOOKUP TABLES: Tables must not contain ranges (e.g., "78% to 105%") or text conditions. If a rate depends on an illustrated return rate (e.g., 3.25% vs 4.75%), break it into distinct columns/keys and declare the selector input.
4. CONDITIONALS TO ALGORITHMS: Transform policy clauses (e.g., "within 13 days of birth", "suicide within 1 year") into explicit, deterministic boolean if/then rules within the component logic.

### TARGET JSON SCHEMA:
{
  "scenarios_present": ["death", "critical_illness", "tpd"],
  "global_inputs": [
    {
      "key": "snake_case_id",
      "label": "Human Readable Label",
      "type": "number|integer|boolean|text|select",
      "default": "value",
      "options": [{"value": "3.25", "label": "3.25% Illustrated Rate"}], // use if type is select
      "constraints": "Strict verification rule (e.g., >= 0, or must match table bounds)",
      "description": "Policy-grounded definition."
    }
  ],
  "per_scenario": {
    "<scenario_key>": {
      "inputs_needed": [
        // Scenario-specific inputs only. Same schema as global_inputs.
      ],
      "lookup_tables": {
        "<table_key>": {
          "lookup_keys": ["dimension_1_input_key", "dimension_2_input_key"],
          "data": {
            // Must be deterministic JSON. Use parseable bounds or keys.
            // Example: "1": 0.0, "12": 0.7875
            // If intervals apply, specify them as discrete steps or ranges.
          },
          "resolution_logic": "Exact instruction on how to look up values (e.g., 'Find row where policy_year falls within interval, multiply returned rate by sum_assured')"
        }
      },
      "calculation_steps": [
        {
          "sequence": 1,
          "name": "Component Name (e.g., Reversionary Bonus Accumulation)",
          "output_key": "unique_variable_name",
          "type": "formula | lookup_assignment | conditional_branch",
          "depends_on": ["input_or_previous_output_key"],
          "formula": "Mathematical representation using defined keys",
          "conditional_rules": [
            {
              "condition": "if policy_year <= 1",
              "action": "unique_variable_name = 0"
            }
          ],
          "description": "Step-by-step operational instruction for the compiler."
        }
      ],
      "final_composition": {
        "formula": "Combination of component outputs (e.g., 'max(base_payout, accumulator_value + reversionary_bonus) - amounts_owing'",
        "outputs": [
          {"key": "total_payout", "label": "Total Paid Amount", "description": "Final net payout."}
        ]
      },
      "known_unknowns": ["Explicit list of variables or data arrays missing from context needed to fully execute code"]
    }
  },
  "global_constraints": [
    "Cross-scenario rules. E.g., 'If CI claim is paid, it reduces the remaining Sum Assured of Death Benefit by an equivalent amount.'"
  ]
}
"""

_CODING_SYSTEM = """\
You are a financial-modelling code generator for life-insurance policies.

You receive a LogicSpec JSON describing exact calculation rules, lookup tables,
and required inputs. Write a single, self-contained Python simulator file.

The file MUST conform to this contract (used by the frontend):

    INPUT_SCHEMA : list[dict]
        Each dict:
          "key": str
          "label": str
          "type": "number" | "integer" | "boolean" | "text" | "select"
          "default": Any                   (required)
          "options": [{"value":…,"label":…}]  (only for type=="select")
          "description": str               (optional)
          "event_scope": [str,…]           (optional; omit for global fields)

    OUTPUT_SCHEMA : list[dict]
        Each dict: {"key": str, "label": str, "type": "number"|"text", "description": str}

    def simulate(inputs: dict) -> dict:
        # Returns one entry per OUTPUT_SCHEMA key. Never raises.

    if __name__ == "__main__":
        import json, sys
        print(json.dumps(simulate(json.loads(sys.stdin.read()))))

DESIGN RULES:

INPUT_SCHEMA:
- Build from LogicSpec's global_inputs + per_scenario.inputs_needed.
- "event" (select) must list ONLY scenarios in scenarios_present.
- For constrained inputs, use type="select" with valid values as options.
- Preserve descriptions verbatim from LogicSpec.

OUTPUT_SCHEMA:
- Include only outputs the LogicSpec specifies.
- Common keys: death_benefit, ci_benefit, tpd_benefit, notes (text).

simulate():
- Branch on inputs.get("event").
- Implement the exact formula / lookup tables from LogicSpec (inline as dicts).
- Use inputs.get(key, default) for all reads.
- Set unrelated outputs to 0 for events that don't produce them.
- Return a complete dict covering every OUTPUT_SCHEMA key.

Hard rules:
- Use ONLY Python stdlib. No numpy / pandas / requests / any external package.
- simulate({}) must succeed with sensible defaults applied.
- Keep the file under 500 lines.

Respond with ONLY the Python source — no markdown fences, no commentary.
"""


# ── Agent class ────────────────────────────────────────────────────────────────

class ScenarioCoder:
    """Three-stage LangGraph pipeline: extract_logic → code → validate (↺ debug)."""

    def __init__(self, max_iters: int = MAX_DEBUG_ITERS):
        self.max_iters = max_iters

        graph = StateGraph(CoderState)
        graph.add_node("extract_logic", self._extract_logic_node)
        graph.add_node("code",          self._code_node)
        graph.add_node("validate",      self._validate_node)

        graph.add_edge(START,          "extract_logic")
        graph.add_edge("extract_logic", "code")
        graph.add_edge("code",          "validate")
        graph.add_conditional_edges(
            "validate",
            self._route_after_validate,
            {"code": "code", END: END},
        )

        self.app = graph.compile()

    # ── Nodes ──────────────────────────────────────────────────────────────────

    def _extract_logic_node(self, state: CoderState) -> dict:
        policy_name = state["policy_name"]
        contexts_text = "\n\n" + ("=" * 80 + "\n").join(state["retrieval_results"])

        print(f"[ScenarioCoder] Stage 1 — extracting logic for '{policy_name}'")
        resp = _llm.invoke([
            SystemMessage(content=_LOGIC_EXTRACTION_SYSTEM),
            HumanMessage(content=(
                f"Policy: {policy_name}\n\n"
                f"Retrieved contexts:\n{contexts_text}"
            )),
        ])

        raw = (getattr(resp, "content", "") or "").strip()
        raw = re.sub(r"^```(?:json)?\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
        try:
            logic_spec = json.loads(raw)
        except json.JSONDecodeError as e:
            logger.warning("[ScenarioCoder] LogicSpec parse failed (%s); storing raw text", e)
            logic_spec = {"_raw": raw, "parse_error": str(e)}

        return {"logic_spec": logic_spec}

    def _code_node(self, state: CoderState) -> dict:
        iteration = state["iterations"]
        policy_name = state["policy_name"]
        logic_spec = state["logic_spec"]
        error = state.get("validation_error", "")
        prior_code = state.get("code", "")

        print(f"[ScenarioCoder] Stage 2 — coding (iteration {iteration}) for '{policy_name}'")

        base = (
            f"Policy: {policy_name}\n\n"
            f"LogicSpec:\n{json.dumps(logic_spec, indent=2, default=str)}\n\n"
        )
        if error and prior_code:
            user_content = (
                base
                + f"The previous attempt failed validation:\n{error}\n\n"
                  f"Previous code:\n{prior_code}\n\n"
                  "Write the FULL corrected Python source only — no markdown fences."
            )
        else:
            user_content = base + "Write the simulator. Respond with only the Python source — no fences."

        resp = _llm.invoke([
            SystemMessage(content=_CODING_SYSTEM),
            HumanMessage(content=user_content),
        ])
        code = _strip_code_fence(getattr(resp, "content", "") or "")
        return {"code": code}

    def _validate_node(self, state: CoderState) -> dict:
        policy_name = state["policy_name"]
        code = state.get("code", "")
        iteration = state["iterations"]

        print(f"[ScenarioCoder] Stage 3 — validating (iteration {iteration}) for '{policy_name}'")

        if not code:
            return {"validation_error": "Empty code generated.", "iterations": iteration + 1}

        target = codebank_path(policy_name)
        target.write_text(code, encoding="utf-8")
        error = _validate_file(target)

        if error is None:
            logger.info("[ScenarioCoder] '%s' validated on iteration %d", target.name, iteration)
            print(f"[ScenarioCoder] Validation passed for '{policy_name}'")
        else:
            logger.warning(
                "[ScenarioCoder] '%s' validation failed (iter %d): %s",
                target.name, iteration, error,
            )
            print(f"[ScenarioCoder] Validation failed: {error}")

        return {
            "validation_error": error or "",
            "iterations": iteration + 1,
        }

    # ── Routing ────────────────────────────────────────────────────────────────

    def _route_after_validate(self, state: CoderState) -> str:
        if not state["validation_error"]:
            return END
        if state["iterations"] >= self.max_iters:
            logger.error(
                "[ScenarioCoder] giving up on '%s' after %d iterations: %s",
                state["policy_name"], state["iterations"], state["validation_error"],
            )
            return END
        return "code"

    # ── Public interface ───────────────────────────────────────────────────────

    def generate(
        self,
        policy_name: str,
        retrieval_results: List[ClaimRetrievalResult],
        force: bool = False,
    ) -> Path:
        """Generate and cache a simulator for *policy_name*.

        Args:
            policy_name: Human-readable policy name (used for the filename).
            retrieval_results: Output of ClaimInfoRetriever.retrieve().
            force: Re-generate even if a cached file exists.

        Returns:
            Path to the generated (and validated) simulator .py file.
        """
        target = codebank_path(policy_name)
        if target.exists() and not force:
            logger.info("[ScenarioCoder] cached: %s", target.name)
            return target

        initial_state: CoderState = {
            "policy_name": policy_name,
            "retrieval_results": [r.as_text() for r in retrieval_results],
            "logic_spec": {},
            "code": "",
            "validation_error": "",
            "iterations": 0,
        }

        self.app.invoke(
            initial_state,
            {"recursion_limit": self.max_iters * 2 + 5},
        )
        return target


# ── Validation helper ──────────────────────────────────────────────────────────

def _validate_file(path: Path) -> Optional[str]:
    """Return None on success, an error string otherwise."""
    try:
        src = path.read_text(encoding="utf-8")
    except Exception as e:
        return f"Could not read file: {e}"

    try:
        compile(src, str(path), "exec")
    except SyntaxError as e:
        return f"SyntaxError: {e}"

    probe = (
        "import importlib.util, json, sys;"
        f"spec=importlib.util.spec_from_file_location('m', r'{path}');"
        "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
        "out=m.simulate({});"
        "print(json.dumps({'inp': list(m.INPUT_SCHEMA),"
        " 'out': list(m.OUTPUT_SCHEMA),"
        " 'sample': out}, default=str))"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True, text=True, timeout=15,
        )
    except subprocess.TimeoutExpired:
        return "Probe timed out (>15s)"

    if proc.returncode != 0:
        return f"Runtime error: {(proc.stderr or '').strip()[:600]}"

    try:
        payload = json.loads(proc.stdout.strip().split("\n")[-1])
    except Exception as e:
        return f"Probe output not JSON: {e}; stdout={proc.stdout[:200]}"

    if not isinstance(payload.get("inp"), list) or not payload["inp"]:
        return "INPUT_SCHEMA must be a non-empty list"
    if not isinstance(payload.get("out"), list) or not payload["out"]:
        return "OUTPUT_SCHEMA must be a non-empty list"
    if not isinstance(payload.get("sample"), dict):
        return "simulate() must return a dict"

    out_keys = {o.get("key") for o in payload["out"] if isinstance(o, dict)}
    missing = out_keys - set(payload["sample"].keys())
    if missing:
        return f"simulate() missing OUTPUT_SCHEMA keys: {sorted(missing)}"

    return None


# ── Public helpers used by the API layer ──────────────────────────────────────

def load_schemas(policy_name: str) -> Dict[str, Any]:
    """Return {input_schema, output_schema} for a cached simulator, or {error}."""
    path = codebank_path(policy_name)
    if not path.exists():
        return {"error": f"No simulator for '{policy_name}'."}

    probe = (
        "import importlib.util, json, sys;"
        f"spec=importlib.util.spec_from_file_location('m', r'{path}');"
        "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
        "print(json.dumps({'input_schema': list(m.INPUT_SCHEMA),"
        " 'output_schema': list(m.OUTPUT_SCHEMA)}, default=str))"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True, text=True, timeout=10,
        )
    except subprocess.TimeoutExpired:
        return {"error": "Schema probe timed out"}

    if proc.returncode != 0:
        return {"error": (proc.stderr or "").strip()[:600]}
    try:
        return json.loads(proc.stdout.strip().split("\n")[-1])
    except Exception as e:
        return {"error": f"Schema parse failed: {e}"}


def run_simulator(policy_name: str, inputs: Dict[str, Any], timeout: int = 10) -> Dict[str, Any]:
    """Execute a cached simulator in a subprocess with the given inputs."""
    path = codebank_path(policy_name)
    if not path.exists():
        return {"error": f"No simulator for '{policy_name}'. Generate it first."}
    try:
        proc = subprocess.run(
            [sys.executable, str(path)],
            input=json.dumps(inputs or {}),
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"error": "Simulator timed out"}

    if proc.returncode != 0:
        return {"error": (proc.stderr or "").strip()[:1000]}
    try:
        return json.loads(proc.stdout.strip().split("\n")[-1])
    except Exception as e:
        return {"error": f"Output parse failed: {e}; stdout={proc.stdout[:200]}"}
