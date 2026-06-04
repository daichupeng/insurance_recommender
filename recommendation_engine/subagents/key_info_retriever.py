"""
Key Info Retriever agent.

Checks the **qualitative factors** of a life-insurance policy across four
coverage dimensions and a catch-all "additional perks" scan:

  1. Death coverage — exclusions, beneficiary provisions, claims process,
     riders and accidental-death boosters.
  2. Critical illness coverage — scope of definitions, waiting/survival
     periods, multi-pay vs. single-pay, exclusions.
  3. Disability coverage — definition of disability (own / any / ADL),
     deferred period, waiver of premium, benefit period and indexation.
  4. Additional perks — any other noteworthy benefits not captured above.

Architecture
------------
Like ``claim_info_retriever``, each dimension runs as an independent
LangGraph ``StateGraph``:

    retrieve → review → (refine ↺ retrieve | END)

One :class:`KeyInfoRetriever` instance owns four compiled graphs (one per
dimension).  Each dimension is broken into focused **check items** (e.g.
"death exclusions", "CI waiting period").  The graph runs once per check
item and the results are collected into a :class:`KeyInfoResult`.

The public :meth:`KeyInfoRetriever.retrieve` accepts a policy name /
document and returns one :class:`KeyInfoResult` per dimension.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from tools.RAG import rag_search as _rag_search

logger = logging.getLogger(__name__)
load_dotenv()

_llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_POLICIES_DIR = _PROJECT_ROOT / "raw_policies"

# ── Config ─────────────────────────────────────────────────────────────────────

RETRIEVAL = "rag"           # "rag" | "document"
RELEVANCE_THRESHOLD = 0.45
TOP_K_PER_QUERY = 3
TOP_CONTEXTS_PER_ROUND = 3
MAX_ROUNDS = 3              # fewer than claim_info_retriever — qualitative facts
                             # are generally shallower than benefit formulae


# ── Dimension check items ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class _CheckItem:
    """One focused retrieval task within a coverage dimension."""
    dimension_key: str      # e.g. "death"
    item_key: str           # e.g. "death_exclusions"
    label: str              # human label shown in output
    seed_query: str         # first RAG query sent


# Death coverage checks
_DEATH_CHECKS: List[_CheckItem] = [
    _CheckItem(
        dimension_key="death",
        item_key="death_exclusions",
        label="Death — Exclusions & Contestability",
        seed_query=(
            "death benefit exclusions: non-natural death exclusions, suicide clause "
            "or exclusion, contestability period, circumstances under which the "
            "death benefit is NOT paid"
        ),
    ),
    _CheckItem(
        dimension_key="death",
        item_key="death_beneficiary",
        label="Death — Beneficiary Provisions",
        seed_query=(
            "beneficiary designation: primary beneficiary, contingent beneficiary, "
            "irrevocable vs revocable beneficiary, changing beneficiaries, nominee"
        ),
    ),
    _CheckItem(
        dimension_key="death",
        item_key="death_claims_process",
        label="Death — Claims Process & Timelines",
        seed_query=(
            "death claim process: required documentation for death claim, death "
            "certificate, claim timeline, claim settlement period, how to file "
            "a death benefit claim"
        ),
    ),
    _CheckItem(
        dimension_key="death",
        item_key="death_riders",
        label="Death — Riders & Benefit Interactions",
        seed_query=(
            "accidental death benefit rider, death benefit rider, whether partial "
            "critical illness or disability payout reduces the death benefit sum assured"
        ),
    ),
]

# Critical illness coverage checks
_CI_CHECKS: List[_CheckItem] = [
    _CheckItem(
        dimension_key="critical_illness",
        item_key="ci_definitions",
        label="CI — Scope of Definitions & Severity",
        seed_query=(
            "critical illness definitions: medical criteria for heart attack, "
            "cancer, stroke, specific diagnostic thresholds required for claim "
            "approval, early stage intermediate advanced severity tiers"
        ),
    ),
    _CheckItem(
        dimension_key="critical_illness",
        item_key="ci_waiting_survival",
        label="CI — Waiting & Survival Periods",
        seed_query=(
            "critical illness waiting period, survival period after diagnosis, "
            "days required to survive before CI payout is triggered, exclusion "
            "period from policy inception"
        ),
    ),
    _CheckItem(
        dimension_key="critical_illness",
        item_key="ci_multipay",
        label="CI — Multi-Pay vs Single-Pay & Reset Conditions",
        seed_query=(
            "multi-pay critical illness, multiple claims for different conditions, "
            "single claim terminates policy, reset period between CI claims, "
            "recurring critical illness benefit"
        ),
    ),
    _CheckItem(
        dimension_key="critical_illness",
        item_key="ci_exclusions",
        label="CI — Critical Illness Exclusions",
        seed_query=(
            "critical illness exclusions: self-inflicted injury, drug abuse, "
            "alcohol abuse, high-risk activities, pre-existing conditions excluded "
            "from critical illness cover"
        ),
    ),
]

# Disability coverage checks
_DISABILITY_CHECKS: List[_CheckItem] = [
    _CheckItem(
        dimension_key="disability",
        item_key="disability_definition",
        label="Disability — Definition of Disability",
        seed_query=(
            "definition of total and permanent disability TPD: own occupation "
            "definition, any occupation definition, activities of daily living ADL "
            "criteria, unable to perform job duties"
        ),
    ),
    _CheckItem(
        dimension_key="disability",
        item_key="disability_deferred_period",
        label="Disability — Deferred / Elimination Period",
        seed_query=(
            "deferred period, elimination period, waiting period before disability "
            "payments begin, gap between onset of disability and first payment"
        ),
    ),
    _CheckItem(
        dimension_key="disability",
        item_key="disability_waiver_premium",
        label="Disability — Waiver of Premium",
        seed_query=(
            "waiver of premium on disability, premium waiver benefit, premiums "
            "waived if totally and permanently disabled, policy continues without "
            "payment on disability"
        ),
    ),
    _CheckItem(
        dimension_key="disability",
        item_key="disability_benefit_period",
        label="Disability — Benefit Period & Indexation",
        seed_query=(
            "disability benefit payment period, how long disability payments last, "
            "age at which disability benefits stop, inflation indexation of "
            "disability benefit, benefit indexed to CPI"
        ),
    ),
]

# Additional perks
_PERKS_CHECKS: List[_CheckItem] = [
    _CheckItem(
        dimension_key="perks",
        item_key="perks_additional",
        label="Additional Perks & Benefits",
        seed_query=(
            "additional benefits, special features, unique perks: premium holiday, "
            "guaranteed insurability option, loyalty bonus, health management "
            "benefit, telemedicine, wellness rewards, policy loan, paid-up value, "
            "automatic premium loan, additional riders available"
        ),
    ),
]

ALL_CHECKS: List[_CheckItem] = (
    _DEATH_CHECKS + _CI_CHECKS + _DISABILITY_CHECKS + _PERKS_CHECKS
)


# ── Pydantic models for structured LLM output ──────────────────────────────────

class _ScoredContext(BaseModel):
    index: int = Field(description="1-based index of the context as presented.")
    relevance: float = Field(description="Relevance to the query, 0.0–1.0.")
    reason: str = Field(default="", description="One short clause justifying the score.")
    summary: str = Field(
        default="",
        description=(
            "What qualitative information this context provides about the check "
            "item — specific clauses, conditions, definitions, or provisions — and "
            "what it does NOT cover."
        ),
    )


class _ReviewResult(BaseModel):
    scores: List[_ScoredContext] = Field(
        description="Relevance score for every presented context, by index."
    )
    follow_up_queries: List[str] = Field(
        default_factory=list,
        description=(
            "0–2 follow-up queries targeting missing or incomplete information "
            "for this check item based on the current contexts."
        ),
    )


class _RefineResult(BaseModel):
    sufficient: bool = Field(
        description=(
            "True only if the accumulated information fully addresses the check "
            "item — all relevant clauses, conditions, and provisions are captured."
        )
    )
    missing_info: str = Field(
        default="",
        description="Concrete description of what is still missing. Empty when sufficient.",
    )
    next_query: str = Field(
        default="",
        description=(
            "If not sufficient, the single most important next query to close the gap. "
            "Empty when sufficient."
        ),
    )
    pruned_pending: List[str] = Field(
        default_factory=list,
        description=(
            "Remaining pending queries to keep, deduplicated. Does NOT include next_query."
        ),
    )


class _EvalResult(BaseModel):
    pros: List[str] = Field(
        default_factory=list,
        description=(
            "Concise pros — explicit strengths found in the retrieved information. "
            "Each item is one short sentence."
        ),
    )
    cons: List[str] = Field(
        default_factory=list,
        description=(
            "Concise cons — explicit weaknesses or important omissions found in the "
            "retrieved information. Each item is one short sentence."
        ),
    )


# ── LangGraph state ─────────────────────────────────────────────────────────────

class _KeyRetrieverState(TypedDict):
    dimension_key: str
    item_key: str
    item_label: str
    policy_stem: str
    policy_document: str
    query: str
    pending_queries: List[str]
    queries_used: List[str]
    blocks: List[str]
    contexts: List[dict]
    known_information: List[str]
    seen: List[str]
    sufficient: bool
    missing_info: str
    iterations: int


# ── Result containers ───────────────────────────────────────────────────────────

@dataclass
class RetrievedContext:
    text: str
    relevance: float
    query: str
    round_no: int


@dataclass
class CheckItemResult:
    """Findings for one focused check item."""
    dimension_key: str
    item_key: str
    item_label: str
    contexts: List[RetrievedContext] = field(default_factory=list)
    known_information: List[str] = field(default_factory=list)
    sufficient: bool = False
    missing_info: str = ""
    queries_used: List[str] = field(default_factory=list)
    rounds_run: int = 0

    def as_text(self) -> str:
        head = (
            f"#### {self.item_label}  "
            f"(sufficient={self.sufficient}, rounds={self.rounds_run})"
        )
        if self.missing_info and not self.sufficient:
            head += f"\nStill missing: {self.missing_info}"
        if self.known_information:
            head += "\nFindings:\n" + "\n".join(f"  - {k}" for k in self.known_information)
        body = "\n\n".join(
            f"[relevance={c.relevance:.2f} | round {c.round_no} | query: {c.query}]\n{c.text}"
            for c in self.contexts
        ) or "(no relevant contexts found)"
        return f"{head}\n\n{body}"


@dataclass
class KeyInfoResult:
    """All check-item results for one coverage dimension."""
    dimension_key: str
    dimension_label: str
    check_results: List[CheckItemResult] = field(default_factory=list)

    def as_text(self) -> str:
        header = f"## {self.dimension_label}"
        body = "\n\n---\n\n".join(r.as_text() for r in self.check_results)
        return f"{header}\n\n{body}"


@dataclass
class PolicyEvaluation:
    """Concise pros and cons derived from all KeyInfoResult dimensions."""
    pros: List[str] = field(default_factory=list)
    cons: List[str] = field(default_factory=list)


# ── Helpers ─────────────────────────────────────────────────────────────────────

def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _resolve_policy_stem(policy_name: str) -> Optional[str]:
    if not _POLICIES_DIR.exists() or not policy_name:
        return None
    target = _normalise(policy_name)
    for md in _POLICIES_DIR.rglob("*.md"):
        if _normalise(md.stem) == target:
            return md.stem
    return None


def _split_rag_results(raw: str) -> List[str]:
    raw = (raw or "").strip()
    if not raw or raw.startswith("[RAG index not built]") or raw == "No matching chunks found.":
        return []
    blocks = re.split(r"\n\n(?=--- Result \d+)", raw)
    return [b.strip() for b in blocks if b.strip()]


def _dedup_key(block: str) -> str:
    stripped = re.sub(r"^---\s*Result\s+\d+\s*\(score=[^)]*\)\s*---\s*\n?", "", block).strip()
    return re.sub(r"\s+", " ", stripped)


def _key_info_to_payload(results: "List[KeyInfoResult]") -> list:
    """Serialise KeyInfoResult objects to the plain-dict format used by the DB and SSE."""
    out = []
    for dim in results:
        checks = []
        for chk in dim.check_results:
            checks.append({
                "item_key":    chk.item_key,
                "item_label":  chk.item_label,
                "sufficient":  chk.sufficient,
                "findings":    chk.known_information,
                "missing_info": chk.missing_info,
            })
        out.append({
            "dimension_key":   dim.dimension_key,
            "dimension_label": dim.dimension_label,
            "checks":          checks,
        })
    return out


_CHUNK_SIZE = 800
_CHUNK_OVERLAP = 200


def _chunk_document(text: str) -> List[str]:
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + _CHUNK_SIZE
        chunks.append(text[start:end])
        start += _CHUNK_SIZE - _CHUNK_OVERLAP
    return chunks


def _score_chunk(chunk: str, query: str) -> float:
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    chunk_terms = set(re.findall(r"[a-z0-9]+", chunk.lower()))
    if not query_terms:
        return 0.0
    return len(query_terms & chunk_terms) / len(query_terms)


def _document_search(query: str, document: str, top_k: int) -> List[str]:
    if not document:
        return []
    chunks = _chunk_document(document)
    scored = sorted(
        ((chunk, _score_chunk(chunk, query)) for chunk in chunks),
        key=lambda x: x[1],
        reverse=True,
    )
    return [chunk for chunk, _ in scored[:top_k]]


_EVAL_SYSTEM = """\
You are an expert insurance analyst. You are given the qualitative findings retrieved \
from a life-insurance policy document, organised by dimension (death, critical illness, \
disability, additional perks).

Your task: produce a concise, honest pros-and-cons evaluation of this specific policy \
versus a typical standard Singapore life-insurance policy.

STRICT RULES:
1. Only evaluate what is EXPLICITLY stated in the findings. If information was not found, \
do NOT infer a negative (e.g. absent claims-process details ≠ slow claims processing). \
2. Additional perks and loyalty/wellness benefits are ALWAYS a pro when explicitly present \
— list them, but keep each point concise (one phrase).
3. Each pro or con must be a single, standalone sentence. No bullet sub-points.
4. Aim for 3–6 pros and 1–4 cons. If the evidence only supports fewer, use fewer — \
do not pad.
5. Write in plain language a layperson can understand. No jargon without explanation.
"""

_evaluator = _llm.with_structured_output(_EvalResult)


def _build_evaluation(results: List["KeyInfoResult"]) -> "PolicyEvaluation":
    """Call the LLM once over all dimension findings to produce pros and cons."""
    sections: List[str] = []
    for r in results:
        lines = [f"### {r.dimension_label}"]
        for chk in r.check_results:
            lines.append(f"**{chk.item_label}** (sufficient={chk.sufficient})")
            if chk.known_information:
                lines.extend(f"  - {k}" for k in chk.known_information)
            else:
                lines.append("  - (no information retrieved)")
            if not chk.sufficient and chk.missing_info:
                lines.append(f"  Missing: {chk.missing_info}")
        sections.append("\n".join(lines))

    prompt = _EVAL_SYSTEM + "\n\nFINDINGS:\n\n" + "\n\n".join(sections)
    try:
        result: _EvalResult = _evaluator.invoke([SystemMessage(content=prompt)])
        return PolicyEvaluation(pros=result.pros, cons=result.cons)
    except Exception as exc:
        logger.warning("[KeyInfoRetriever] evaluation failed: %s", exc)
        return PolicyEvaluation()


# ── Per-item retrieval graph ────────────────────────────────────────────────────

class _ItemGraph:
    """retrieve → review → (refine ↺ retrieve | END) for one check item."""

    def __init__(
        self,
        retrieval: str,
        max_rounds: int,
        threshold: float,
        top_k: int,
        top_contexts: int,
    ):
        self.retrieval = retrieval
        self.max_rounds = max_rounds
        self.threshold = threshold
        self.top_k = top_k
        self.top_contexts = top_contexts
        self._reviewer = _llm.with_structured_output(_ReviewResult)
        self._refiner = _llm.with_structured_output(_RefineResult)

        graph = StateGraph(_KeyRetrieverState)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("review",   self._review_node)
        graph.add_node("refine",   self._refine_node)

        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "review")
        graph.add_edge("review", "refine")
        graph.add_conditional_edges(
            "refine",
            self._route,
            {"retrieve": "retrieve", "end": END},
        )
        self.app = graph.compile()

    # ── Backend search ─────────────────────────────────────────────────────────

    def _search(self, query: str, policy_stem: str, policy_document: str) -> List[str]:
        if self.retrieval == "document":
            print(f"[KeyInfoRetriever] document search query={query!r}")
            return _document_search(query, policy_document, self.top_k)
        print(f"[KeyInfoRetriever] RAG query={query!r} policy_stem={policy_stem!r}")
        try:
            raw = _rag_search(query, policy_name=policy_stem or "", top_k=self.top_k)
        except Exception as exc:
            logger.warning("[KeyInfoRetriever] rag_search failed for %r: %s", query, exc)
            return []
        return _split_rag_results(raw)

    # ── Nodes ──────────────────────────────────────────────────────────────────

    def _retrieve_node(self, state: _KeyRetrieverState) -> dict:
        query = state["query"]
        print(
            f"[KeyInfoRetriever] {state['item_key']} round {state['iterations'] + 1}"
            f"/{self.max_rounds} query={query!r}"
        )
        blocks = self._search(query, state["policy_stem"], state.get("policy_document", ""))
        return {
            "blocks": blocks,
            "queries_used": state["queries_used"] + [query],
            "iterations": state["iterations"] + 1,
        }

    def _review_node(self, state: _KeyRetrieverState) -> dict:
        query = state["query"]
        blocks = state["blocks"]
        item_label = state["item_label"]
        print(f"[KeyInfoRetriever] Reviewing {item_label!r} query={query!r}")

        if not blocks:
            return {"pending_queries": state["pending_queries"]}

        review = self._call_reviewer(item_label, query, blocks, state["known_information"])

        contexts = list(state["contexts"])
        known = list(state["known_information"])
        seen = list(state["seen"])

        scored = sorted(
            (s for s in review.scores if 1 <= s.index <= len(blocks)),
            key=lambda s: s.relevance,
            reverse=True,
        )
        kept = 0
        for s in scored:
            if s.relevance < self.threshold or kept >= self.top_contexts:
                continue
            text = blocks[s.index - 1]
            fingerprint = _dedup_key(text)
            if fingerprint in seen:
                continue
            seen.append(fingerprint)
            contexts.append({
                "text": text,
                "relevance": s.relevance,
                "query": query,
                "round_no": state["iterations"],
            })
            summary = (s.summary or "").strip()
            if summary:
                known.append(summary)
            kept += 1

        if kept == 0:
            print(f"[KeyInfoRetriever] {state['item_key']} all contexts were duplicates.")
            return {
                "contexts": contexts,
                "known_information": known,
                "seen": seen,
                "pending_queries": state["pending_queries"],
            }

        pending = list(state["pending_queries"])
        for q in review.follow_up_queries:
            q = (q or "").strip()
            if q and q not in state["queries_used"] and q not in pending:
                pending.append(q)

        return {
            "contexts": contexts,
            "known_information": known,
            "seen": seen,
            "pending_queries": pending,
        }

    def _refine_node(self, state: _KeyRetrieverState) -> dict:
        pending = list(state["pending_queries"])
        known_text = "\n".join(f"- {k}" for k in state["known_information"]) or "(nothing yet)"
        used_text = "\n".join(f"- {q}" for q in state["queries_used"]) or "(none)"
        pending_text = "\n".join(f"- {q}" for q in pending) or "(none)"

        prompt = (
            "You are deciding whether enough policy-document context has been collected "
            f"to fully characterise the **{state['item_label']}** check item for a "
            "life-insurance policy, and — if not — what to search for next.\n\n"
            f"Everything known so far:\n{known_text}\n\n"
            f"Queries already run (do NOT repeat):\n{used_text}\n\n"
            f"Candidate pending queries:\n{pending_text}\n\n"
            "Judge whether the known facts collectively and completely address the "
            "check item — relevant clauses, conditions, definitions, exclusions, "
            "and provisions. Missing something specific counts as insufficient.\n\n"
            "If sufficient, set `sufficient=true`, leave `next_query` empty.\n\n"
            "If NOT sufficient, set `sufficient=false`, describe what is missing in "
            "`missing_info`, then choose the single most important next query. Return "
            "the remaining pending queries in `pruned_pending`, removing duplicates."
        )
        try:
            plan: _RefineResult = self._refiner.invoke([SystemMessage(content=prompt)])
            if plan.sufficient:
                print(f"[KeyInfoRetriever] {state['item_key']} → sufficient")
                return {"sufficient": True, "missing_info": "", "pending_queries": []}
            next_query = (plan.next_query or "").strip()
            if not next_query:
                raise ValueError("sufficient=False but next_query empty")
            pruned = [
                q.strip() for q in plan.pruned_pending
                if q and q.strip() and q.strip() != next_query
            ]
            pruned = [q for q in pruned if q not in state["queries_used"]]
            print(
                f"[KeyInfoRetriever] {state['item_key']} → next={next_query!r} "
                f"pending={len(pruned)} missing={plan.missing_info!r}"
            )
            return {
                "sufficient": False,
                "missing_info": plan.missing_info,
                "query": next_query,
                "pending_queries": pruned,
            }
        except Exception as exc:
            logger.warning("[KeyInfoRetriever] refine failed: %s; fallback to pending.", exc)
            if not pending:
                return {"sufficient": False, "missing_info": str(exc), "pending_queries": []}
            next_query = pending.pop(0)
            return {"sufficient": False, "missing_info": "", "query": next_query, "pending_queries": pending}

    # ── Routing ────────────────────────────────────────────────────────────────

    def _route(self, state: _KeyRetrieverState) -> str:
        if state["sufficient"]:
            return "end"
        if state["iterations"] >= self.max_rounds:
            print(f"[KeyInfoRetriever] {state['item_key']} hit max rounds ({self.max_rounds}).")
            return "end"
        if not state.get("query"):
            return "end"
        return "retrieve"

    # ── Reviewer LLM call ──────────────────────────────────────────────────────

    def _call_reviewer(
        self,
        item_label: str,
        query: str,
        blocks: List[str],
        known_information: List[str],
    ) -> _ReviewResult:
        numbered = "\n\n".join(f"[Context {i}]\n{b}" for i, b in enumerate(blocks, 1))
        known_section = (
            "Already known:\n" + "\n".join(f"  - {k}" for k in known_information)
            if known_information
            else "Already known: (nothing yet)"
        )
        prompt = (
            "You are assessing policy-document contexts to characterise the "
            f"**{item_label}** check item for a life-insurance policy.\n\n"
            f"{known_section}\n\n"
            f"Search query for this round:\n{query}\n\n"
            "For each context below:\n"
            "1. Score relevance 0.0–1.0 (using the Section heading path and "
            "surrounding context in addition to the matched text).\n"
            "2. In the `summary` field, state what qualitative fact, clause, "
            "condition, or provision it establishes about the check item, and "
            "what it does NOT cover.\n"
            "3. Propose 0–2 follow-up queries for information that appears "
            "incomplete or missing in these contexts (do not re-propose already "
            "known items).\n\n"
            f"Contexts:\n{numbered}"
        )
        try:
            return self._reviewer.invoke([SystemMessage(content=prompt)])
        except Exception as exc:
            logger.warning("[KeyInfoRetriever] reviewer failed: %s", exc)
            return _ReviewResult(
                scores=[_ScoredContext(index=i, relevance=self.threshold)
                        for i in range(1, len(blocks) + 1)],
                follow_up_queries=[],
            )

    # ── Run ────────────────────────────────────────────────────────────────────

    def run(self, check: _CheckItem, policy_stem: str, policy_document: str) -> CheckItemResult:
        initial: _KeyRetrieverState = {
            "dimension_key": check.dimension_key,
            "item_key": check.item_key,
            "item_label": check.label,
            "policy_stem": policy_stem,
            "policy_document": policy_document,
            "query": check.seed_query,
            "pending_queries": [],
            "queries_used": [],
            "blocks": [],
            "contexts": [],
            "known_information": [],
            "seen": [],
            "sufficient": False,
            "missing_info": "",
            "iterations": 0,
        }
        final = self.app.invoke(initial, {"recursion_limit": self.max_rounds * 3 + 5})
        return CheckItemResult(
            dimension_key=check.dimension_key,
            item_key=check.item_key,
            item_label=check.label,
            contexts=[RetrievedContext(**c) for c in final["contexts"]],
            known_information=final["known_information"],
            sufficient=final["sufficient"],
            missing_info=final["missing_info"],
            queries_used=final["queries_used"],
            rounds_run=final["iterations"],
        )


# ── Public agent class ──────────────────────────────────────────────────────────

_DIMENSION_LABELS = {
    "death": "Death Coverage",
    "critical_illness": "Critical Illness Coverage",
    "disability": "Disability Coverage",
    "perks": "Additional Perks & Benefits",
}

_DIMENSION_CHECKS: dict[str, List[_CheckItem]] = {
    "death": _DEATH_CHECKS,
    "critical_illness": _CI_CHECKS,
    "disability": _DISABILITY_CHECKS,
    "perks": _PERKS_CHECKS,
}


class KeyInfoRetriever:
    """Qualitative policy checker across death, CI, disability, and perks dimensions.

    Each dimension runs a set of focused check items independently.  Each check
    item uses its own retrieve → review → refine loop so that highly specific
    queries (e.g. "waiver of premium on disability") are kept separate from
    broad ones (e.g. "definition of disability").

    On every call to :meth:`retrieve`, the DB cache is checked first.  If a
    complete record already exists the RAG/document search is skipped entirely
    and the cached results are returned immediately.  After a fresh retrieval
    the results are persisted to the DB automatically.
    """

    def __init__(
        self,
        retrieval: str = RETRIEVAL,
        max_rounds: int = MAX_ROUNDS,
        threshold: float = RELEVANCE_THRESHOLD,
        top_k: int = TOP_K_PER_QUERY,
        top_contexts: int = TOP_CONTEXTS_PER_ROUND,
        dimensions: Optional[List[str]] = None,
    ):
        if retrieval not in ("rag", "document"):
            raise ValueError(f"retrieval must be 'rag' or 'document', got {retrieval!r}")
        self.retrieval = retrieval
        self.dimensions = dimensions or list(_DIMENSION_LABELS.keys())
        self._item_graph = _ItemGraph(
            retrieval=retrieval,
            max_rounds=max_rounds,
            threshold=threshold,
            top_k=top_k,
            top_contexts=top_contexts,
        )

    # ── DB helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _load_from_db(policy_name: str) -> Optional[tuple[List[KeyInfoResult], PolicyEvaluation]]:
        """Return (results, evaluation) from the DB cache, or None on miss."""
        try:
            from db.policy_cache import load_key_info
            cached = load_key_info(policy_name)
        except Exception as exc:
            logger.warning("[KeyInfoRetriever] DB load failed for '%s': %s", policy_name, exc)
            return None

        if cached is None:
            return None

        print(f"[KeyInfoRetriever] Cache HIT for '{policy_name}' (retrieved_at={cached['retrieved_at']})")

        results: List[KeyInfoResult] = []
        for dim in cached["check_results"]:
            check_results: List[CheckItemResult] = []
            for chk in dim.get("checks", []):
                check_results.append(CheckItemResult(
                    dimension_key=dim["dimension_key"],
                    item_key=chk["item_key"],
                    item_label=chk["item_label"],
                    known_information=chk.get("findings", []),
                    sufficient=chk.get("sufficient", False),
                    missing_info=chk.get("missing_info", ""),
                ))
            results.append(KeyInfoResult(
                dimension_key=dim["dimension_key"],
                dimension_label=dim["dimension_label"],
                check_results=check_results,
            ))

        evaluation = PolicyEvaluation(
            pros=cached.get("pros", []),
            cons=cached.get("cons", []),
        )
        return results, evaluation

    @staticmethod
    def _save_to_db(
        policy_name: str,
        results: List[KeyInfoResult],
        evaluation: PolicyEvaluation,
        check_results_payload: List[dict],
    ) -> None:
        """Persist results and evaluation to the DB (best-effort)."""
        try:
            from db.policy_cache import save_key_info

            contexts_by_item: List[dict] = []
            for dim in results:
                for chk in dim.check_results:
                    for ctx in chk.contexts:
                        contexts_by_item.append({
                            "dimension_key": chk.dimension_key,
                            "item_key":      chk.item_key,
                            "item_label":    chk.item_label,
                            "context_text":  ctx.text,
                            "relevance":     ctx.relevance,
                            "query":         ctx.query,
                            "round_no":      ctx.round_no,
                        })

            save_key_info(
                policy_name=policy_name,
                check_results_payload=check_results_payload,
                pros=evaluation.pros,
                cons=evaluation.cons,
                contexts_by_item=contexts_by_item,
            )
        except Exception as exc:
            logger.warning("[KeyInfoRetriever] DB save failed for '%s': %s", policy_name, exc)

    # ── Public retrieve ────────────────────────────────────────────────────────

    def retrieve(
        self,
        policy_name: str = "",
        policy_document: str = "",
    ) -> tuple[List[KeyInfoResult], PolicyEvaluation]:
        """Run all configured dimensions for *policy_name*, then evaluate.

        Checks the SQLite cache first.  On a cache hit the RAG/document search
        is skipped and the stored results are returned directly.  On a cache
        miss the full retrieval pipeline runs and the results are saved to the
        DB before returning.

        Args:
            policy_name: Human-readable policy name. Used to scope RAG searches.
            policy_document: Full markdown text of the policy. Required when
                retrieval='document'.

        Returns:
            Tuple of (list of :class:`KeyInfoResult` per dimension,
            :class:`PolicyEvaluation` with pros and cons).
        """
        # ── 1. DB cache lookup ─────────────────────────────────────────────────
        if policy_name:
            cached = self._load_from_db(policy_name)
            if cached is not None:
                return cached

        print(f"[KeyInfoRetriever] Cache MISS for '{policy_name}' — running retrieval")

        # ── 2. Resolve document / RAG stem ─────────────────────────────────────
        if self.retrieval == "document":
            if not policy_document:
                logger.warning(
                    "[KeyInfoRetriever] retrieval='document' but no policy_document "
                    "provided for '%s'; results will be empty.", policy_name,
                )
            policy_stem = policy_name or ""
        else:
            policy_stem = _resolve_policy_stem(policy_name) or ""
            if policy_name and not policy_stem:
                logger.warning(
                    "[KeyInfoRetriever] no .md stem for '%s'; searching all policies.",
                    policy_name,
                )

        # ── 3. Run retrieval per dimension ─────────────────────────────────────
        results: List[KeyInfoResult] = []
        for dim_key in self.dimensions:
            checks = _DIMENSION_CHECKS.get(dim_key, [])
            label = _DIMENSION_LABELS.get(dim_key, dim_key)
            print(f"\n[KeyInfoRetriever] === Dimension: {label} ({len(checks)} checks) ===")
            check_results: List[CheckItemResult] = []
            for check in checks:
                check_results.append(
                    self._item_graph.run(check, policy_stem, policy_document)
                )
            results.append(
                KeyInfoResult(
                    dimension_key=dim_key,
                    dimension_label=label,
                    check_results=check_results,
                )
            )

        # ── 4. Evaluate pros and cons ──────────────────────────────────────────
        print("\n[KeyInfoRetriever] === Evaluating pros and cons ===")
        evaluation = _build_evaluation(results)
        print(
            f"[KeyInfoRetriever] Evaluation: {len(evaluation.pros)} pros, "
            f"{len(evaluation.cons)} cons"
        )

        # ── 5. Persist to DB ───────────────────────────────────────────────────
        if policy_name:
            check_results_payload = _key_info_to_payload(results)
            self._save_to_db(policy_name, results, evaluation, check_results_payload)

        return results, evaluation


# ── CLI ─────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Usage: python -m recommendation_engine.subagents.key_info_retriever [policy_name] [rag|document] [dim,dim,...]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    mode = sys.argv[2] if len(sys.argv) > 2 else RETRIEVAL
    dims = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    for res in KeyInfoRetriever(retrieval=mode, dimensions=dims).retrieve(name):
        print("\n" + "=" * 80)
        print(res.as_text())
