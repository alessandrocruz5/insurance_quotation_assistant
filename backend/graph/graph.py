"""
LangGraph state machine for the ShieldBase Insurance Quotation Assistant.

Graph topology
──────────────
START → router
  router → rag_node              (conversational intent)
  router → quote_router          (transactional intent)
  router → graceful_switch_node  (mid-flow intent switch)

  quote_router → select_product_node | collect_details_node
               | validate_node | generate_quote_node | confirm_quote_node

  validate_node    → collect_details_node  (errors found)
  validate_node    → generate_quote_node   (valid)

  confirm_quote_node → END                 (accepted)
  confirm_quote_node → collect_details_node (adjust)
  confirm_quote_node → router              (restart)

Response nodes (rag_node, select_product_node, collect_details_node,
generate_quote_node, graceful_switch_node) → END

Exports
───────
compiled_graph : CompiledStateGraph — the ready-to-invoke graph instance.
build_graph    : factory function used in tests to get a fresh instance.
"""

import logging

from langgraph.graph import END, START, StateGraph

from backend.graph.edges.conditions import (
    route_after_confirm,
    route_after_validate,
    route_by_mode,
    route_quote_step,
)
from backend.graph.nodes.collect_details import collect_details_node
from backend.graph.nodes.confirm_quote import confirm_quote_node
from backend.graph.nodes.generate_quote import generate_quote_node
from backend.graph.nodes.graceful_switch import graceful_switch_node
from backend.graph.nodes.quote_router import quote_router_node
from backend.graph.nodes.rag_node import rag_node
from backend.graph.nodes.router import router_node
from backend.graph.nodes.select_product import select_product_node
from backend.graph.nodes.validate import validate_node
from backend.graph.state import GraphState

logger = logging.getLogger(__name__)


def build_graph() -> StateGraph:
    """Construct and return the uncompiled StateGraph.

    Call .compile() on the result to obtain a runnable graph.
    Exposed separately so tests can compile with custom checkpointers.
    """
    graph: StateGraph = StateGraph(GraphState)

    # ── Register nodes ────────────────────────────────────────────────────────
    graph.add_node("router", router_node)
    graph.add_node("rag_node", rag_node)
    graph.add_node("quote_router", quote_router_node)
    graph.add_node("select_product_node", select_product_node)
    graph.add_node("collect_details_node", collect_details_node)
    graph.add_node("validate_node", validate_node)
    graph.add_node("generate_quote_node", generate_quote_node)
    graph.add_node("confirm_quote_node", confirm_quote_node)
    graph.add_node("graceful_switch_node", graceful_switch_node)

    # ── Entry point ───────────────────────────────────────────────────────────
    graph.add_edge(START, "router")

    # ── Router → mode branches ────────────────────────────────────────────────
    graph.add_conditional_edges(
        "router",
        route_by_mode,
        {
            "conversational": "rag_node",
            "transactional": "quote_router",
            "graceful_switch": "graceful_switch_node",
        },
    )

    # ── Transactional sub-routing ─────────────────────────────────────────────
    graph.add_conditional_edges(
        "quote_router",
        route_quote_step,
        {
            "select_product": "select_product_node",
            "collect_details": "collect_details_node",
            "validate": "validate_node",
            "generate": "generate_quote_node",
            "confirm": "confirm_quote_node",
        },
    )

    # ── Validation routing ────────────────────────────────────────────────────
    graph.add_conditional_edges(
        "validate_node",
        route_after_validate,
        {
            "collect_details": "collect_details_node",
            "generate": "generate_quote_node",
        },
    )

    # ── Confirmation routing ──────────────────────────────────────────────────
    graph.add_conditional_edges(
        "confirm_quote_node",
        route_after_confirm,
        {
            "end": END,
            "collect_details": "collect_details_node",
            "router": "router",
            "confirm": "confirm_quote_node",
        },
    )

    # ── Terminal edges (response nodes → END) ─────────────────────────────────
    graph.add_edge("rag_node", END)
    graph.add_edge("select_product_node", END)
    graph.add_edge("collect_details_node", END)
    graph.add_edge("generate_quote_node", END)
    graph.add_edge("graceful_switch_node", END)

    logger.debug("StateGraph built successfully")
    return graph


# Module-level compiled graph — import this for production use.
compiled_graph = build_graph().compile()
