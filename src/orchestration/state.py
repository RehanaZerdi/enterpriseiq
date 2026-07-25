"""
Orchestration state module for EnterpriseIQ.

Defines the TypedDict state schema passed between nodes in the LangGraph CRAG/Self-RAG workflow.
"""

from typing import Dict, List, TypedDict


class GraphState(TypedDict):
    """
    Represents the operational state of the EnterpriseIQ LangGraph orchestration graph.
    
    This state object is passed between nodes and edges, serving as the central
    data store for a single user query execution.
    
    Fields:
        question: The user's input query string.
        tenant_id: The identifier of the tenant associated with the request (for data isolation).
        user_role: The role of the user requesting information (admin, HR manager, or employee) for RBAC enforcement.
        chat_history: A list of preceding dialogue turns in the current session for context.
        retrieved_chunks: A list of retrieved document chunks matching the query.
        relevance_scores: A list of matching scores mapped to each of the retrieved chunks.
        answer: The final response text generated for the user.
        sources: A list of source file paths or document names cited in the generated answer.
        confidence: The confidence score calculated for the accuracy of the generated answer.
        needs_web_fallback: Boolean flag indicating if retrieved chunks were insufficient and require a Tavily web search fallback.
        language: The detected language of the input query for localized routing.
    """
    question: str
    tenant_id: str
    user_role: str
    chat_history: List[dict]
    retrieved_chunks: List[dict]
    relevance_scores: List[float]
    answer: str
    sources: List[str]
    confidence: float
    needs_web_fallback: bool
    language: str
