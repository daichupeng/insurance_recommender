from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from recommendation_engine.subagents.key_info_retriever import (
    KeyInfoResult,
    KeyInfoRetriever,
    PolicyEvaluation,
)
from schema.models import UserRequirements

load_dotenv()

logger = logging.getLogger(__name__)

_llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

_ANALYSIS_SYSTEM = """You are an expert Singapore insurance analyst assessing policy suitability for a specific user profile.

You will receive:
1. A user's insurance requirements.
2. Qualitative findings about a policy across death, critical illness, disability, and additional perks dimensions.
3. Pre-computed pros and cons from the coverage analysis.

Your task:
- Score the policy 1-5 for this user (5 = excellent fit, 1 = poor fit).
- Identify up to 4 types of people/profiles this policy suits well.
- Identify up to 3 types of people/profiles this policy does NOT suit.
- List 3-5 concise pros specific to this user's requirements.
- List 1-4 concise cons specific to this user's requirements.
- Write a 2-3 sentence summary positioning this policy for this user.

STRICT RULES:
- The score must reflect how well the policy matches THIS user's requirements, not the policy's general quality.
- Only reference facts explicitly present in the findings provided.
- pros and cons must be standalone single sentences.
- suited_for and not_suited_for must describe profile types or personas, not policy features.
- Be direct and concrete — avoid vague language like "may be suitable for" or "could potentially".
"""


class _AnalysisOutput(BaseModel):
    suited_for: List[str] = Field(
        description="Up to 4 profile types or personas this policy suits well."
    )
    not_suited_for: List[str] = Field(
        description="Up to 3 profile types or personas this policy does NOT suit."
    )
    score: int = Field(
        description="1 to 5 rating of fit for this specific user. 5 = excellent fit, 1 = poor fit."
    )
    score_rationale: str = Field(
        description="One sentence explaining why this score was assigned for this user."
    )
    pros: List[str] = Field(
        description="3 to 5 concise pros relevant to this user's requirements."
    )
    cons: List[str] = Field(
        description="1 to 4 concise cons relevant to this user's requirements."
    )
    summary: str = Field(
        description="2 to 3 sentence positioning statement for this user."
    )


@dataclass
class PolicyAnalysisResult:
    policy_name: str
    suited_for: List[str]
    not_suited_for: List[str]
    score: int
    score_rationale: str
    pros: List[str]
    cons: List[str]
    summary: str


class AnalyzerError(Exception):
    """Raised when qualitative analysis cannot be completed for a policy."""
    pass


class QualitativeAnalyzer:
    """Analyzes a single policy's suitability for a specific user.

    Reuses KeyInfoRetriever's DB cache first; falls back to full RAG retrieval.
    """

    def __init__(self) -> None:
        # retrieval="rag" is default; will degrade gracefully if index is unavailable
        self._retriever = KeyInfoRetriever(retrieval="rag")
        self._analyzer = _llm.with_structured_output(_AnalysisOutput)

    def analyze(
        self,
        policy_name: str,
        user_requirements: UserRequirements,
    ) -> PolicyAnalysisResult:
        """Run qualitative analysis for a single policy against the user's requirements.

        Args:
            policy_name: Exact policy name as stored in the DB and codebank.
            user_requirements: The user's profile and coverage requirements.

        Returns:
            PolicyAnalysisResult with suitability assessment and 1-5 score.

        Raises:
            AnalyzerError: If retrieval or LLM analysis fails.
        """
        try:
            key_info_results, evaluation = self._load_or_retrieve(policy_name)
            output = self._run_analysis(policy_name, user_requirements, key_info_results, evaluation)
            return PolicyAnalysisResult(
                policy_name=policy_name,
                suited_for=output.suited_for,
                not_suited_for=output.not_suited_for,
                score=output.score,
                score_rationale=output.score_rationale,
                pros=output.pros or evaluation.pros,
                cons=output.cons or evaluation.cons,
                summary=output.summary,
            )
        except AnalyzerError:
            raise
        except Exception as exc:
            raise AnalyzerError(f"Analysis failed for '{policy_name}': {exc}") from exc

    def _load_or_retrieve(
        self, policy_name: str
    ) -> Tuple[List[KeyInfoResult], PolicyEvaluation]:
        cached = KeyInfoRetriever._load_from_db(policy_name)
        if cached is not None:
            logger.info("Qualitative analysis: cache hit for '%s'", policy_name)
            return cached
        logger.info("Qualitative analysis: running full retrieval for '%s'", policy_name)
        return self._retriever.retrieve(policy_name=policy_name)

    def _run_analysis(
        self,
        policy_name: str,
        user_requirements: UserRequirements,
        key_info_results: List[KeyInfoResult],
        evaluation: PolicyEvaluation,
    ) -> _AnalysisOutput:
        findings_text = "\n\n".join(r.as_text() for r in key_info_results) or "(no findings available)"
        pros_text = "\n".join(f"- {p}" for p in evaluation.pros) or "(none)"
        cons_text = "\n".join(f"- {c}" for c in evaluation.cons) or "(none)"

        user_message = (
            f"User requirements:\n{user_requirements.to_text()}\n\n"
            f"Policy: {policy_name}\n\n"
            f"Pre-computed pros:\n{pros_text}\n\n"
            f"Pre-computed cons:\n{cons_text}\n\n"
            f"Coverage findings:\n{findings_text}"
        )

        return self._analyzer.invoke(
            [
                SystemMessage(content=_ANALYSIS_SYSTEM),
                HumanMessage(content=user_message),
            ]
        )
