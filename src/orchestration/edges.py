"""
LangGraph conditional edges module for EnterpriseIQ.

Defines decision-making routing logic for the CRAG/Self-RAG orchestration graph.
"""

from src.orchestration.state import GraphState


def route_after_classification(state: GraphState) -> str:
    """
    Determines whether the query needs document retrieval or can be answered directly.
    
    Args:
        state: The current GraphState.
        
    Returns:
        "generate_direct" if no retrieval is needed, else "retrieve".
    """
    # If retrieval is not needed, proceed to direct response step
    if not state.get("needs_web_fallback", False) and state.get("answer") == "I can answer this directly.":
        return "generate_direct"
    return "retrieve"


def route_after_grading(state: GraphState) -> str:
    """
    Determines whether to trigger web search fallback or proceed to answer generation.
    
    Args:
        state: The current GraphState.
        
    Returns:
        "web_fallback" if the graded chunks are insufficient, else "generate".
    """
    # If relevance score average was low, route to Tavily web search
    if state.get("needs_web_fallback", False):
        return "web_fallback"
    return "generate"
