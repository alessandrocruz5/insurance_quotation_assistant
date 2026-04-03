"""
Quote router node — pass-through node within the transactional flow.

Its sole purpose is to serve as the anchor for the conditional edge that
dispatches to the correct quote-step sub-node.  All routing logic lives in
edges/conditions.py::route_quote_step.
"""

import logging

from backend.graph.state import GraphState

logger = logging.getLogger(__name__)


def quote_router_node(state: GraphState) -> dict:
    """Pass-through; routing is handled entirely by the conditional edge."""
    logger.debug("quote_router_node: current quote_step=%s", state.get("quote_step"))
    return {}
