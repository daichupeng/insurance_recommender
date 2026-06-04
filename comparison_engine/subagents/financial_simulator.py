from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv

from recommendation_engine.subagents.claim_info_retriever import ClaimInfoRetriever
from recommendation_engine.subagents.scenario_coder import (
    ScenarioCoder,
    codebank_path,
    load_schemas,
    run_simulator,
)
from schema.models import UserRequirements

load_dotenv()

logger = logging.getLogger(__name__)

# Maps UserRequirements field names to possible INPUT_SCHEMA key names in simulators.
# The simulator keys vary by policy; we try each alias in order.
_FIELD_ALIASES: Dict[str, List[str]] = {
    "age": ["age", "entry_age", "current_age", "insured_age"],
    "gender": ["gender", "sex"],
    "smoker": ["smoker", "smoking_status", "is_smoker", "smoker_status"],
    "sum_assured": ["sum_assured", "sum_insured", "face_amount", "basic_sum_assured"],
    "coverage_term": ["coverage_term", "policy_term", "coverage_term_years", "term"],
    "premium_term": ["premium_term", "premium_payment_term", "premium_payment_period"],
}


class SimulatorError(Exception):
    """Raised when the financial simulator cannot be built or run for a policy."""
    pass


class FinancialSimulator:
    """Builds (if needed) and runs the financial simulator for a single policy.

    Uses the existing codebank file if present; otherwise runs ClaimInfoRetriever
    and ScenarioCoder to generate the simulator first.
    When inputs required by the simulator are missing from UserRequirements,
    delegates to the caller-supplied ask_user_fn to collect them interactively.
    """

    def __init__(self) -> None:
        self._coder = ScenarioCoder()
        self._retriever = ClaimInfoRetriever(retrieval="rag")

    def process(
        self,
        policy_name: str,
        user_requirements: UserRequirements,
        ask_user_fn: Callable[[List[dict]], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Build (if needed) and run the financial simulator for a policy.

        Args:
            policy_name: Exact policy name matching the codebank filename convention.
            user_requirements: Current user profile; used to pre-fill simulator inputs.
            ask_user_fn: Callable that receives a list of schema field dicts for missing
                inputs and returns a dict of {key: value} answers. Called at most once.

        Returns:
            Dict from simulate() — keys match OUTPUT_SCHEMA of the generated simulator.

        Raises:
            SimulatorError: On any build, schema-load, or run failure.
        """
        try:
            return self._run(policy_name, user_requirements, ask_user_fn)
        except SimulatorError:
            raise
        except Exception as exc:
            raise SimulatorError(
                f"Unexpected error processing simulator for '{policy_name}': {exc}"
            ) from exc

    def _run(
        self,
        policy_name: str,
        user_requirements: UserRequirements,
        ask_user_fn: Callable[[List[dict]], Dict[str, Any]],
    ) -> Dict[str, Any]:
        # Step 1: ensure simulator file exists
        sim_path = codebank_path(policy_name)
        if not sim_path.exists():
            logger.info("Simulator not found for '%s'; building now.", policy_name)
            retrieval_results = self._retriever.retrieve(policy_name=policy_name)
            generated = self._coder.generate(
                policy_name,
                [r.__dict__ if hasattr(r, "__dict__") else r for r in retrieval_results],
            )
            if not generated or not generated.exists():
                raise SimulatorError(
                    f"Simulator generation failed for '{policy_name}': file not created."
                )

        # Step 2: load input/output schemas
        schemas = load_schemas(policy_name)
        if "error" in schemas:
            raise SimulatorError(
                f"Cannot load schemas for '{policy_name}': {schemas['error']}"
            )
        input_schema: List[dict] = schemas.get("input_schema", [])

        # Step 3: resolve inputs from UserRequirements
        inputs = self._resolve_inputs(input_schema, user_requirements)

        # Step 4: identify genuinely missing fields
        missing_fields = self._find_missing(input_schema, inputs)

        # Step 5: ask user for any missing fields
        if missing_fields:
            logger.info(
                "Asking user for %d missing input(s) for '%s'.", len(missing_fields), policy_name
            )
            answers = ask_user_fn(missing_fields)
            inputs.update(answers)

        # Step 6: run simulator
        result = run_simulator(policy_name, inputs)
        if isinstance(result, dict) and "error" in result:
            raise SimulatorError(
                f"Simulator execution failed for '{policy_name}': {result['error']}"
            )

        return result

    def _resolve_inputs(
        self,
        input_schema: List[dict],
        user_requirements: UserRequirements,
    ) -> Dict[str, Any]:
        """Build an inputs dict from schema defaults, then override with UserRequirements values."""
        inputs: Dict[str, Any] = {}

        # Start with schema defaults for everything
        for field in input_schema:
            key = field.get("key", "")
            default = field.get("default")
            if key and default is not None and default != "":
                inputs[key] = default

        # Map UserRequirements fields using aliases
        req_values: Dict[str, Any] = {
            "age": user_requirements.age,
            "gender": user_requirements.gender,
            "smoker": user_requirements.smoker,
            "sum_assured": user_requirements.sum_assured,
            "coverage_term": user_requirements.coverage_term,
            "premium_term": user_requirements.premium_term,
        }

        schema_keys = {f.get("key", "") for f in input_schema}
        for req_field, value in req_values.items():
            if value is None:
                continue
            for alias in _FIELD_ALIASES.get(req_field, [req_field]):
                if alias in schema_keys:
                    inputs[alias] = value
                    break

        return inputs

    def _find_missing(
        self, input_schema: List[dict], resolved: Dict[str, Any]
    ) -> List[dict]:
        """Return schema field dicts for inputs that have no resolved value and no usable default."""
        missing = []
        for field in input_schema:
            key = field.get("key", "")
            if not key:
                continue
            if key in resolved:
                continue
            default = field.get("default")
            if default is not None and default != "":
                continue
            missing.append(field)
        return missing
