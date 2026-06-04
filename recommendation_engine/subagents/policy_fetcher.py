"""
Policy Fetcher Agent — LangGraph pipeline that:

  1. extract_params  — LLM maps UserRequirements → CrawlerParams (structured output)
  2. call_crawler    — invokes the Playwright crawler on comparefirst.sg
  3. parse_policies  — LLM normalises raw policy dicts into NormalizedPolicy structs
  4. check_download  — checks / downloads missing PDFs, converts to MD, computes ROI
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Annotated, Callable, List, Optional
import operator

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from schema.models import UserRequirements
from tools.policy_tools import check_policy_exists, download_policy_pdf
from tools.calculator import life_insurance_roi

logger = logging.getLogger(__name__)
load_dotenv()

_llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))


class _Timer:
    def __init__(self, label: str):
        self.label = label
        self._start = None

    def __enter__(self):
        self._start = time.perf_counter()
        logger.info("[PolicyFetcher] ▶ %s …", self.label)
        return self

    def __exit__(self, *_):
        elapsed = time.perf_counter() - self._start
        logger.info("[PolicyFetcher] ✓ %s  %.2fs", self.label, elapsed)


# ── Pydantic models ────────────────────────────────────────────────────────────

class CrawlerParams(BaseModel):
    product_type: str  = Field(description="One of: term, whole, endowment")
    dob: str           = Field(description="Date of birth DD/MM/YYYY")
    gender: str        = Field(description="M or F")
    smoker: bool       = Field(description="True if applicant smokes")
    ci: bool           = Field(description="True if Critical Illness benefit is required")
    sum_assured:    int = Field(default=500000, description="Sum assured SGD (term/whole)")
    coverage_term:  int = Field(default=20, description="Coverage term years (term/endowment)")
    premium_term:   int = Field(default=20, description="Premium payment term years (whole)")
    premium_amount: int = Field(default=300, description="Annual premium SGD (endowment)")


class NormalizedPolicy(BaseModel):
    policy_name: str          = Field(description="Full name: '<Insurer> <Product Name>'")
    insurer: str              = Field(description="Insurer company name")
    sub_type: str             = Field(default="")
    sub_information: str      = Field(default="")
    annual_premium: str       = Field(default="N/A")
    coverage_term_years: str  = Field(default="N/A")
    premium_term_years: str   = Field(default="N/A")
    total_premium: str        = Field(default="N/A")
    distribution_cost: str    = Field(default="N/A")
    credit_rating: str        = Field(default="N/A")
    guaranteed_maturity_benefit: str = Field(default="N/A")
    product_summary_url: str  = Field(default="")
    brochure_url: str         = Field(default="")
    return_rate: float        = Field(default=0.0)


class NormalizedPoliciesList(BaseModel):
    policies: List[NormalizedPolicy]


# ── LangGraph state ────────────────────────────────────────────────────────────

class FetcherState(TypedDict):
    requirements_text: str
    crawler_params: Optional[dict]
    raw_json: str
    normalized: List[dict]
    enriched: List[dict]
    messages: Annotated[List, operator.add]


# ── Crawler tool ───────────────────────────────────────────────────────────────

@tool
def crawl_comparefirst(
    product_type: str,
    dob: str,
    gender: str,
    smoker: bool,
    ci: bool,
    count: int = 10,
    sum_assured: int = 500000,
    coverage_term: int = 20,
    premium_term: int = 20,
    premium_amount: int = 300,
) -> str:
    """
    Crawl comparefirst.sg and return the top N life-insurance policies as JSON.

    Args:
        product_type:   One of "term", "whole", "endowment".
        dob:            Date of birth in DD/MM/YYYY format.
        gender:         "M" or "F".
        smoker:         True if the applicant smokes.
        ci:             True if Critical Illness benefit is required.
        count:          How many policies to return (default 10).
        sum_assured:    Desired sum assured in SGD (term / whole life).
        coverage_term:  Coverage term in years (term / endowment).
        premium_term:   Premium payment term in years (whole life).
        premium_amount: Annual premium amount in SGD (endowment only).
    """
    from tools.policyCrawler.crawler import crawl_policies
    import re as _re
    # Guard: ensure dob is a valid DD/MM/YYYY string, never None or "None"
    if not dob or not _re.match(r"\d{2}/\d{2}/\d{4}", str(dob)):
        raise ValueError(f"crawl_comparefirst: invalid dob={dob!r}. Must be DD/MM/YYYY.")
    try:
        print(f"[Fetching Policies]: {product_type} | dob={dob} gender={gender} smoker={smoker} ci={ci}")
        results = crawl_policies(
            product_type=product_type,
            dob=dob,
            gender=gender,
            smoker=smoker,
            ci=ci,
            sum_assured=sum_assured,
            premium_amount=premium_amount,
            coverage_term=coverage_term,
            premium_term=premium_term,
            count=count,
            headless=True,
        )
        return json.dumps(results, ensure_ascii=False)
    except Exception as exc:
        logger.error("[PolicyFetcher] crawl_comparefirst error: %s", exc, exc_info=True)
        return json.dumps({"error": str(exc)})


# ── Agent class ────────────────────────────────────────────────────────────────

class PolicyFetcher:
    """
    Fetch, parse, and locally cache policies from comparefirst.sg.
    LangGraph pipeline: extract_params → call_crawler → parse_policies → check_download
    """

    def __init__(self, count: int = 3):
        self.count = count

    def fetch(
        self,
        requirements: UserRequirements,
        on_policy_found: Optional[Callable] = None,
        confirm_params_callback: Optional[Callable[[dict], Optional[dict]]] = None,
    ) -> List[dict]:
        """
        Run the full fetcher pipeline and return a list of normalised policy dicts.

        on_policy_found(policy_dict) is called incrementally as each policy is processed.
        confirm_params_callback(params) optionally lets the caller review crawler params
        before crawling starts.
        """
        t_total = time.perf_counter()
        logger.info("[PolicyFetcher] ══════ Starting fetch (count=%d) ══════", self.count)

        req_text = requirements.to_text()

        initial: FetcherState = {
            "requirements_text": req_text,
            "crawler_params": None,
            "raw_json": "",
            "normalized": [],
            "enriched": [],
            "messages": [],
        }

        def _extract_with_confirm(state: FetcherState) -> dict:
            out = PolicyFetcher._node_extract_params(state)
            if confirm_params_callback is None:
                return out
            try:
                edited = confirm_params_callback(out.get("crawler_params") or {})
            except Exception as exc:
                logger.warning("[PolicyFetcher] confirm_params_callback raised: %s", exc)
                edited = None
            if isinstance(edited, dict) and edited:
                merged = {**(out.get("crawler_params") or {}), **edited}
                return {"crawler_params": merged}
            return out

        def _crawl_with_count(state: FetcherState) -> dict:
            state = dict(state)
            state["crawler_params"] = {**state["crawler_params"], "count": self.count}
            return PolicyFetcher._node_call_crawler(state)

        g = StateGraph(FetcherState)
        g.add_node("extract_params",  _extract_with_confirm)
        g.add_node("call_crawler",    _crawl_with_count)
        g.add_node("parse_policies",  PolicyFetcher._node_parse_policies)
        g.add_node("check_download",  PolicyFetcher._make_check_download_node(on_policy_found))

        g.add_edge(START,            "extract_params")
        g.add_edge("extract_params", "call_crawler")
        g.add_edge("call_crawler",   "parse_policies")
        g.add_edge("parse_policies", "check_download")
        g.add_edge("check_download", END)
        app = g.compile()

        final = app.invoke(initial)
        result = final.get("enriched", [])

        elapsed = time.perf_counter() - t_total
        logger.info(
            "[PolicyFetcher] ══════ Done — %d policies in %.2fs ══════",
            len(result), elapsed,
        )
        return result

    @staticmethod
    def _make_check_download_node(on_policy_found: Optional[Callable]):
        def _node(state: FetcherState) -> dict:
            policies = state["normalized"]
            crawler_params = state.get("crawler_params", {})
            if not policies:
                return {"enriched": []}

            logger.info("[PolicyFetcher] Checking / downloading %d policies …", len(policies))
            enriched = []

            ptype = crawler_params.get("product_type", "term")
            dob = crawler_params.get("dob", "01/01/1990")
            try:
                age = 2026 - int(dob.split("/")[-1])
            except Exception:
                age = 30
            gender = crawler_params.get("gender", "M")
            sum_assured = float(crawler_params.get("sum_assured", 500000))
            coverage_term = int(crawler_params.get("coverage_term", 20))

            for i, p in enumerate(policies):
                policy_name = p.get("policy_name", "")
                product_summary_url = p.get("product_summary_url", "")
                insurer = (
                    p.get("insurer", policy_name.split()[0] if policy_name else "unknown").lower()
                )

                # Compute ROI
                try:
                    annual_premium_str = p.get("annual_premium", "0")
                    import re
                    annual_premium = float(re.sub(r"[^0-9.]", "", annual_premium_str) or "0")
                    premium_term_str = p.get("premium_term_years", str(coverage_term))
                    pterm_match = re.search(r"\d+", premium_term_str)
                    premium_term = int(pterm_match.group()) if pterm_match else coverage_term

                    roi = life_insurance_roi(
                        insurance_type=ptype,
                        annual_premium=annual_premium,
                        premium_term=premium_term,
                        age=age,
                        gender="male" if gender.upper() == "M" else "female",
                        sum_assured=sum_assured,
                        coverage_term=coverage_term,
                    )
                    p["return_rate"] = roi
                except Exception as e:
                    logger.warning("[PolicyFetcher] ROI calc error for %s: %s", policy_name, e)
                    p["return_rate"] = 0.0

                # Check / download PDF
                exists = check_policy_exists.invoke({"policy_name": policy_name})
                p["local_pdf_available"] = exists

                if not exists and product_summary_url:
                    status = download_policy_pdf.invoke({
                        "policy_name": policy_name,
                        "product_summary_url": product_summary_url,
                        "insurer": insurer,
                    })
                    p["download_status"] = status
                    p["local_pdf_available"] = (
                        "Already exists" in status or "Downloaded" in status
                    )
                else:
                    p["download_status"] = (
                        "Already in local DB" if exists else "No product summary URL"
                    )

                logger.info(
                    "  [%d/%d] %-5s  %s",
                    i + 1, len(policies), p["local_pdf_available"], policy_name,
                )
                enriched.append(p)

                if on_policy_found:
                    try:
                        on_policy_found(dict(p))
                    except Exception as cb_exc:
                        logger.warning("[PolicyFetcher] on_policy_found error: %s", cb_exc)

            return {"enriched": enriched}

        return _node

    @staticmethod
    def _node_extract_params(state: FetcherState) -> dict:
        with _Timer("extract_params (LLM)"):
            extractor = _llm.with_structured_output(CrawlerParams)
            current_year = 2026
            prompt = (
                "You are a parameter extractor for a life-insurance policy crawler.\n\n"
                "Given the user's insurance requirements, extract the crawler parameters.\n\n"
                "Rules:\n"
                f"- dob: REQUIRED. Convert to DD/MM/YYYY. If only age given, compute as "
                f"01/01/{current_year} minus the age (e.g. age 30 → 01/01/{current_year - 30}). "
                "NEVER output None, null, or 'unknown' — always produce a valid date string.\n"
                "- product_type: pick among 'term', 'whole', 'endowment'. Default 'term'.\n"
                "- gender: 'M' for male, 'F' for female. Default 'M'.\n"
                "- smoker: True only if explicitly mentioned as smoker.\n"
                "- ci: True if critical illness / CI benefit mentioned.\n"
                "- sum_assured: desired coverage in SGD. Default 500000.\n"
                "- coverage_term: years. Default 20. For whole life use 99 as placeholder.\n"
                "- premium_term: payment term years (whole life). Default 20.\n"
                "- premium_amount: annual premium for endowment. Default 300.\n\n"
                f"User requirements:\n{state['requirements_text']}"
            )
            try:
                params: CrawlerParams = extractor.invoke([SystemMessage(content=prompt)])
                p = params.model_dump()
                # Hard fallback: if LLM still produced a bad DOB, fix it from age
                dob = str(p.get("dob", "") or "").strip()
                import re as _re
                if not dob or not _re.match(r"\d{2}/\d{2}/\d{4}", dob):
                    # Try to parse age from requirements text
                    age_match = _re.search(r"Age:\s*(\d+)", state["requirements_text"])
                    if age_match:
                        birth_year = current_year - int(age_match.group(1))
                    else:
                        birth_year = current_year - 35  # last-resort default
                    p["dob"] = f"01/01/{birth_year}"
                    logger.warning(
                        "[PolicyFetcher] LLM produced bad dob %r — corrected to %s",
                        dob, p["dob"],
                    )
                logger.info("[PolicyFetcher] Extracted params: %s", p)
                return {"crawler_params": p}
            except Exception as exc:
                logger.error("[PolicyFetcher] param extraction failed: %s", exc)
                age_match = __import__("re").search(r"Age:\s*(\d+)", state["requirements_text"])
                birth_year = current_year - int(age_match.group(1)) if age_match else 1991
                defaults = CrawlerParams(
                    product_type="term", dob=f"01/01/{birth_year}",
                    gender="M", smoker=False, ci=False,
                )
                return {"crawler_params": defaults.model_dump()}

    @staticmethod
    def _node_call_crawler(state: FetcherState) -> dict:
        p = state["crawler_params"]
        with _Timer(f"crawl_comparefirst ({p['product_type']})"):
            raw = crawl_comparefirst.invoke(p)
        logger.info("[PolicyFetcher] Crawler raw output (%d chars)", len(raw))
        return {"raw_json": raw}

    @staticmethod
    def _node_parse_policies(state: FetcherState) -> dict:
        raw = state["raw_json"]
        try:
            probe = json.loads(raw)
            if isinstance(probe, dict) and "error" in probe:
                logger.error("[PolicyFetcher] Crawler returned error: %s", probe["error"])
                return {"normalized": []}
        except json.JSONDecodeError:
            logger.error("[PolicyFetcher] Crawler returned non-JSON: %s", raw[:200])
            return {"normalized": []}

        with _Timer("parse_policies (LLM)"):
            parser = _llm.with_structured_output(NormalizedPoliciesList)
            prompt = (
                "You are a data normaliser for insurance policy records.\n\n"
                "Given a JSON array of raw policy objects from a web crawler, "
                "normalise each one into the required structured format.\n\n"
                "Rules:\n"
                "- policy_name: '<insurer> <product_name>' (combine both fields).\n"
                "- sub_type / sub_information: keep exactly as-is.\n"
                "- annual_premium: 'S$ NNN' format, clean number.\n"
                "- coverage_term_years / premium_term_years: number as string, "
                "or 'Whole Life'.\n"
                "- total_premium / distribution_cost: 'S$ NNN' or 'N/A'.\n"
                "- credit_rating: full rating string.\n"
                "- URLs: keep exactly as-is.\n\n"
                f"Raw crawler output:\n{raw}"
            )
            try:
                result: NormalizedPoliciesList = parser.invoke([SystemMessage(content=prompt)])
                policies = [p.model_dump() for p in result.policies]
                logger.info("[PolicyFetcher] LLM normalised %d policies", len(policies))
                return {"normalized": policies}
            except Exception as exc:
                logger.error("[PolicyFetcher] LLM parse failed: %s", exc, exc_info=True)
                return {"normalized": []}
