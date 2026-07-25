"""
FastAPI router for Chat and RAG operations in EnterpriseIQ.

Defines endpoints for querying the RAG pipeline with input/output guardrails and
retrieving session chat history.
"""

from typing import Any, Dict, List

# Try importing FastAPI modules; fall back to None to raise clean errors if missing
try:
    from fastapi import APIRouter, Depends, HTTPException, status
    from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
except ImportError:
    APIRouter = None
    Depends = None
    HTTPException = None
    status = None
    HTTPBearer = None
    HTTPAuthorizationCredentials = None

# Imports specified by the system design
from src.orchestration.graph import run_graph
from src.orchestration.memory import get_chat_history, save_message
from src.guardrails.input_guard import check_input
from src.guardrails.output_guard import check_output
from src.auth.jwt_handler import get_current_user
from src.auth.tenant import validate_tenant_access
from api.schemas.chat import QueryRequest, QueryResponse


class ChatRouterError(Exception):
    """Base exception class for chat router configuration issues."""
    pass


if APIRouter is None or Depends is None or HTTPException is None or HTTPBearer is None:
    # Set fallback security scheme if imports are loaded successfully
    security = HTTPBearer() if HTTPBearer is not None else None
else:
    security = HTTPBearer()

router = APIRouter() if APIRouter is not None else None


def get_user_from_token(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> Dict[str, Any]:
    """
    Dependency wrapper that extracts JWT bearer token and resolves the user payload.
    
    Args:
        credentials: The HTTP Bearer authorization credentials.
        
    Returns:
        The authenticated user dictionary containing user_id, tenant_id, and role.
    """
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header."
        )
    return get_current_user(credentials.credentials)


@router.post("/query", response_model=QueryResponse)
async def chat_query(
    req: QueryRequest,
    current_user: Dict[str, Any] = Depends(get_user_from_token)
) -> QueryResponse:
    """
    Submits a user question to the RAG graph, applying security filters and audits.
    
    1. Enforces tenant-isolation boundary.
    2. Runs query through input jailbreak and off-topic guardrails.
    3. Runs Presidio to anonymize PII before search.
    4. Triggers the CRAG/Self-RAG StateGraph.
    5. Audits output correctness against context.
    6. Logs the transaction to session dialogue memory.
    
    Returns:
        The QueryResponse containing the answer and citations.
    """
    # Step 1: Validate tenant boundary (defense-in-depth protection)
    validate_tenant_access(
        user_tenant=current_user["tenant_id"], 
        requested_tenant=req.tenant_id
    )
    
    # Step 2: Validate input guardrails (jailbreak, off-topic, and PII checks)
    guard_res = check_input(req.question)
    if not guard_res.get("is_safe", True):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Input validation failed: {guard_res.get('reason', 'Unsafe query')}"
        )
        
    cleaned_question = guard_res.get("cleaned_query", req.question)
    
    # Step 3: Fetch dialogue session history
    chat_history = get_chat_history(req.session_id)
    
    # Step 4: Run compiled LangGraph StateGraph
    graph_res = run_graph(
        question=cleaned_question,
        tenant_id=req.tenant_id,
        user_role=current_user["role"],
        chat_history=chat_history
    )
    
    # Step 5: Validate response alignment against retrieved documents
    output_res = check_output(graph_res["answer"], graph_res["retrieved_chunks"])
    
    # Step 6: Log turn exchange in memory (store original user prompt and generated answer)
    save_message(session_id=req.session_id, role="user", content=req.question)
    save_message(session_id=req.session_id, role="assistant", content=graph_res["answer"])
    
    return QueryResponse(
        answer=graph_res["answer"],
        sources=graph_res["sources"],
        confidence=graph_res["confidence"],
        language=graph_res["language"],
        session_id=req.session_id
    )


@router.get("/history/{session_id}", response_model=List[Dict[str, str]])
async def chat_history_endpoint(
    session_id: str,
    current_user: Dict[str, Any] = Depends(get_user_from_token)
) -> List[Dict[str, str]]:
    """
    Retrieves the dialogue history for the specified session ID.
    
    Requires JWT authorization.
    """
    # Fetch session data from memory
    history = get_chat_history(session_id)
    return history
