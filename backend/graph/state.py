"""Typed graph state and safe initial-state helpers for the LangGraph workflow."""

from typing import Annotated, Literal, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

GraphMode = Literal["conversational", "transactional", "unknown"]
QuoteStep = Literal[
    "idle",
    "select_product",
    "collect_details",
    "validate",
    "generate",
    "confirm",
]
InsuranceType = Literal["auto", "home", "life"]


class GraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_input: str

    mode: GraphMode
    previous_mode: str

    retrieved_docs: list[str]

    quote_step: QuoteStep
    insurance_type: Optional[InsuranceType]
    collected_data: dict
    edit_target: Optional[str]
    validation_errors: list[str]
    quote_result: Optional[dict]
    quote_accepted: Optional[bool]


def create_initial_state(
    user_input: str = "",
    messages: Optional[list[BaseMessage]] = None,
    **overrides: object,
) -> GraphState:
    """Return a fresh, fully-populated GraphState.

    Lists and dicts are recreated on every call so test runs and sessions cannot
    accidentally share mutable state.
    """
    state: GraphState = {
        "messages": list(messages or []),
        "user_input": user_input,
        "mode": "unknown",
        "previous_mode": "",
        "retrieved_docs": [],
        "quote_step": "idle",
        "insurance_type": None,
        "collected_data": {},
        "edit_target": None,
        "validation_errors": [],
        "quote_result": None,
        "quote_accepted": None,
    }
    state.update(overrides)
    return state
