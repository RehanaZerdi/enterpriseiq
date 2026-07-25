"""
LangGraph workflow orchestrator module for EnterpriseIQ.

Assembles and compiles the StateGraph workflow (CRAG/Self-RAG nodes and edges).
Exposes the entry point run_graph to execute user queries.
"""

from typing import Any, Dict, List

# Try importing LangGraph components
try:
    from langgraph.graph import StateGraph, END
except ImportError:
    StateGraph = None
    END = "__end__"  # Standard LangGraph end sentinel string representation

# Import State, Nodes, and Edges
from src.orchestration.state import GraphState
from src.orchestration.nodes import (
    classify_query,
    retrieve_documents,
    grade_documents,
    web_search_fallback,
    generate_answer,
    check_answer,
    NodesError
)
from src.orchestration.edges import (
    route_after_classification,
    route_after_grading
)


class GraphCompilationError(Exception):
    """Raised when the LangGraph workflow compilation fails."""
    pass


def generate_direct(state: GraphState) -> GraphState:
    """
    Pass-through node representing direct execution path.
    
    Used when query classification determines no documents are needed.
    """
    return state


# 1. Initialize StateGraph
compiled_graph = None

if StateGraph is not None:
    workflow = StateGraph(GraphState)
    
    # 2. Add all nodes
    workflow.add_node("classify_query", classify_query)
    workflow.add_node("retrieve_documents", retrieve_documents)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("web_search_fallback", web_search_fallback)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("check_answer", check_answer)
    workflow.add_node("generate_direct", generate_direct)
    
    # 3. Set Entry Point
    workflow.set_entry_point("classify_query")
    
    # 4. Add Edges and Conditional Edges
    workflow.add_conditional_edges(
        "classify_query",
        route_after_classification,
        {
            "generate_direct": "generate_direct",
            "retrieve": "retrieve_documents"
        }
    )
    
    workflow.add_edge("retrieve_documents", "grade_documents")
    
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "web_fallback": "web_search_fallback",
            "generate": "generate_answer"
        }
    )
    
    workflow.add_edge("web_search_fallback", "generate_answer")
    workflow.add_edge("generate_answer", "check_answer")
    workflow.add_edge("check_answer", END)
    workflow.add_edge("generate_direct", END)
    
    # 5. Compile the Workflow
    try:
        compiled_graph = workflow.compile()
    except Exception as e:
        raise GraphCompilationError(f"Failed compiling StateGraph workflow: {e}") from e


def run_graph(
    question: str,
    tenant_id: str,
    user_role: str,
    chat_history: List[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Executes the compiled LangGraph workflow for a single user query.
    
    Args:
        question: The user input query string.
        tenant_id: The tenant identifier namespace.
        user_role: The role classification of the requesting user.
        chat_history: Dialogue turns array in the format [{"role": "user/assistant", "content": "text"}, ...]
        
    Returns:
        A dictionary response structured as:
        {
            "answer": str,
            "sources": List[str],
            "confidence": float,
            "language": str
        }
        
    Raises:
        GraphCompilationError: If LangGraph dependencies are missing.
        NodesError: If any node execution step fails.
    """
    if compiled_graph is None:
        raise GraphCompilationError(
            "StateGraph workflow was not compiled. Ensure 'langgraph' is installed: 'pip install langgraph'."
        )
        
    if chat_history is None:
        chat_history = []
        
    # Setup the initial state dictionary matching GraphState specifications
    initial_state: GraphState = {
        "question": question,
        "tenant_id": tenant_id,
        "user_role": user_role,
        "chat_history": chat_history,
        "retrieved_chunks": [],
        "relevance_scores": [],
        "answer": "",
        "sources": [],
        "confidence": 0.0,
        "needs_web_fallback": False,
        "language": ""
    }
    
    try:
        # Run graph execution synchronously
        final_state = compiled_graph.invoke(initial_state)
    except Exception as node_err:
        raise NodesError(f"LangGraph execution halted on node exception: {node_err}") from node_err
        
    return {
        "answer": final_state.get("answer", ""),
        "sources": final_state.get("sources", []),
        "confidence": final_state.get("confidence", 0.0),
        "language": final_state.get("language", ""),
        "retrieved_chunks": final_state.get("retrieved_chunks", [])
    }
