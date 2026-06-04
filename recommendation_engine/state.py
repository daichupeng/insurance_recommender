from typing import List, TypedDict, Annotated, Optional, Dict, Any
import operator

from schema.models import UserRequirements, Policy


class AgentState(TypedDict):
    """State passed between nodes in the LangGraph workflow."""
    # Node 1: Requirement analysis
    messages: Annotated[List[dict], operator.add]
    user_requirements: Optional[UserRequirements]

    # Node 2: Policy fetching (crawl comparefirst.sg + embed docs)
    crawled_policies: List[dict]       # raw normalised dicts from crawler
    policies: List[Policy]             # enriched policy objects with documents

    # Node 3: ROI calculation
    roi_results: Dict[str, float]      # policy_name → ROI

    # Node 4: Key info retrieval (qualitative coverage details)
    key_info_results: Dict[str, list]          # policy_name → List[KeyInfoResult]

    # Loop guard
    iterations: int
