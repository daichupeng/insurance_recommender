"""
Core Pydantic models shared across the insurance recommendation workflow.
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ── User Requirements ─────────────────────────────────────────────────────────

class RequirementItem(BaseModel):
    category: str = Field(description="Category, e.g. 'coverage', 'budget', 'beneficiary'")
    description: str = Field(description="Plain-text description of the requirement")
    value: Optional[str] = Field(default=None, description="Specific value if applicable")


class UserRequirements(BaseModel):
    """Aggregated insurance needs extracted from the user conversation."""
    product_type: str = Field(
        default="term",
        description="One of: term, whole, endowment",
    )
    dob: Optional[str] = Field(default=None, description="Date of birth DD/MM/YYYY")
    age: Optional[int] = Field(default=None, description="Age in years")
    gender: Optional[str] = Field(default=None, description="M or F")
    smoker: bool = Field(default=False)
    critical_illness: bool = Field(default=False, description="CI benefit required")
    sum_assured: int = Field(default=500_000, description="Desired sum assured SGD")
    coverage_term: int = Field(default=20, description="Coverage term in years")
    premium_term: int = Field(default=20, description="Premium payment term in years")
    budget_annual: Optional[int] = Field(default=None, description="Max annual premium SGD")
    requirements: List[RequirementItem] = Field(default_factory=list)
    raw_text: str = Field(default="", description="Original user input text")

    def to_text(self) -> str:
        lines = [
            f"Product type: {self.product_type}",
            f"Age: {self.age or 'unknown'}  |  DOB: {self.dob or 'unknown'}",
            f"Gender: {self.gender or 'unknown'}  |  Smoker: {self.smoker}",
            f"Critical illness benefit: {self.critical_illness}",
            f"Sum assured: S${self.sum_assured:,}",
            f"Coverage term: {self.coverage_term} years",
            f"Premium term: {self.premium_term} years",
            f"Annual budget: {'S$' + str(self.budget_annual) if self.budget_annual else 'not specified'}",
        ]
        if self.requirements:
            lines.append("Additional requirements:")
            for r in self.requirements:
                lines.append(f"  - [{r.category}] {r.description}" + (f" = {r.value}" if r.value else ""))
        return "\n".join(lines)


# ── Policy ────────────────────────────────────────────────────────────────────

class PolicyBasicInfo(BaseModel):
    """Normalised policy data as returned by the comparefirst.sg crawler."""
    policy_name: str = Field(description="Full name: '<Insurer> <Product Name>'")
    insurer: str = Field(description="Insurer company name")
    sub_type: str = Field(default="")
    sub_information: str = Field(default="")
    annual_premium: str = Field(default="N/A")
    coverage_term_years: str = Field(default="N/A")
    premium_term_years: str = Field(default="N/A")
    total_premium: str = Field(default="N/A")
    distribution_cost: str = Field(default="N/A")
    credit_rating: str = Field(default="N/A")
    guaranteed_maturity_benefit: str = Field(default="N/A")
    product_summary_url: str = Field(default="")
    brochure_url: str = Field(default="")
    return_rate: float = Field(default=0.0, description="ROI / IRR")
    local_pdf_available: bool = Field(default=False)
    download_status: str = Field(default="")


class Policy(BaseModel):
    """Full policy record that flows through the pipeline."""
    policy_name: str
    insurer: str
    basic_info: Dict[str, Any] = Field(default_factory=dict)
    policy_document: str = Field(default="", description="Full markdown text of the policy")
    return_rate: float = Field(default=0.0)
    claim_retrieval_results: List[Any] = Field(default_factory=list)
    simulator_path: Optional[str] = Field(default=None)
