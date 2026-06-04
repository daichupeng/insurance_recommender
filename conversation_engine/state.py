from typing import Annotated, List, Optional, Dict, Any
import operator
from typing_extensions import TypedDict

from schema.models import UserRequirements


class ConversationState(TypedDict):
    """State for the conversation engine."""
    # Full chat history as {"role": "user"|"assistant", "content": str} dicts
    messages: Annotated[List[dict], operator.add]

    # Incrementally built user profile — updated after each turn
    user_profile: Optional[UserRequirements]

    # Set to True once the user has expressed intent to buy life insurance.
    # Persists across turns — never reset to False once confirmed.
    intent_confirmed: bool

    # Sufficiency assessment from the assess node
    is_sufficient: bool
    missing_fields: List[str]   # human-readable list of what's still needed
    sufficiency_reason: str     # short explanation for logging

    # Results from the recommendation engine (populated on the final turn)
    recommendation_result: Optional[Dict[str, Any]]

    # Safety guard against infinite loops
    turn_count: int
