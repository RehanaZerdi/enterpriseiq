"""
LangGraph nodes module for EnterpriseIQ.

Implements node operations for the CRAG/Self-RAG workflow:
- Query classification
- Document retrieval via HyDE + Hybrid search
- Relevance grading
- Tavily web search fallback
- Context-grounded answer generation
- Hallucination and alignment checking
"""

import os
import re
from typing import Any, Dict, List

# Import settings, retrieval methods, and state
from config.settings import settings
from src.orchestration.state import GraphState
from src.retrieval.hyde import generate_hypothetical_answer
from src.retrieval.hybrid_retriever import hybrid_search

# Lazy imports for optional libraries
try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    from langdetect import detect
except ImportError:
    detect = None

try:
    from tavily import TavilyClient
except ImportError:
    TavilyClient = None


class NodesError(Exception):
    """Base exception class for LangGraph node failures."""
    pass


# Global singleton client to reuse connections
_groq_client = None


def _get_groq_client() -> Any:
    """Lazy-initializes and returns the Groq client instance."""
    global _groq_client
    if _groq_client is None:
        if Groq is None:
            raise NodesError(
                "groq package is not installed. Please install it using 'pip install groq'."
            )
            
        api_key = settings.GROQ_API_KEY
        if not api_key:
            # Fallback to environment directly
            api_key = os.environ.get("GROQ_API_KEY", "")
            
        if not api_key:
            raise NodesError(
                "GROQ_API_KEY is not configured in settings. Check your environment/dotenv files."
            )
            
        try:
            _groq_client = Groq(api_key=api_key)
        except Exception as e:
            raise NodesError(f"Failed to initialize Groq client: {e}") from e
            
    return _groq_client


def _call_groq(prompt: str, temperature: float = 0.0, max_tokens: int = 512) -> str:
    """Helper method to run a completion request on Groq's Llama 3.1 8B."""
    client = _get_groq_client()
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        content = completion.choices[0].message.content
        if content is None:
            return ""
        return content.strip()
    except Exception as e:
        raise NodesError(f"Groq completions query failed: {e}") from e


def _extract_numeric_score(llm_output: str) -> float:
    """Parses a float score from raw LLM textual output using regular expressions."""
    match = re.search(r"[-+]?\d*\.\d+|\d+", llm_output)
    if match:
        try:
            return float(match.group(0))
        except ValueError:
            return 0.0
    return 0.0


# ==============================================================================
# Graph Node Implementations
# ==============================================================================

def classify_query(state: GraphState) -> GraphState:
    """
    Classifies if the query requires external data retrieval or is a general query.
    
    Detects language of the query and updates the state.
    """
    question = state.get("question", "")
    if not question or not question.strip():
        raise NodesError("Cannot classify an empty or missing query.")

    # 1. Detect query language
    if detect is not None:
        try:
            state["language"] = detect(question)
        except Exception:
            state["language"] = "en"
    else:
        state["language"] = "en"

    # 2. Classify request type using Groq LLM
    prompt = (
        "Determine if the following question is about company-specific policies, procedures, or internal guidelines "
        "(e.g. HR policies, remote work, notice periods, leaves, benefits, IT security, code of conduct) and requires "
        "retrieving documents. Reply with YES or NO only.\n\n"
        f"Question: {question}"
    )
    
    classification = _call_groq(prompt, max_tokens=10).upper()
    
    if "NO" in classification:
        state["needs_web_fallback"] = False
        state["answer"] = "I can answer this directly."
    else:
        state["needs_web_fallback"] = False  # Set to default False; updated during grading
        
    return state


def retrieve_documents(state: GraphState) -> GraphState:
    """
    Generates a hypothetical document using HyDE, then performs a hybrid vector/keyword
    search on the Qdrant database to retrieve matching chunks.
    """
    # Guard condition if query was classified as direct
    if state.get("answer") == "I can answer this directly.":
        state["retrieved_chunks"] = []
        return state
        
    question = state.get("question", "")
    tenant_id = state.get("tenant_id", "")
    
    if not tenant_id:
        raise NodesError("tenant_id is missing in GraphState.")

    try:
        # Step 1: Generate hypothetical policy response
        hypothetical_answer = generate_hypothetical_answer(question)
        
        # Step 2: Query the hybrid index for the tenant
        chunks = hybrid_search(hypothetical_answer, tenant_id, top_k=5)
        
        state["retrieved_chunks"] = chunks
    except Exception as e:
        raise NodesError(f"Error during retrieve_documents node execution: {e}") from e
        
    return state


def grade_documents(state: GraphState) -> GraphState:
    """
    Grades the relevance of each retrieved chunk against the query.
    
    If the average relevance score falls below 0.5, triggers web search fallback.
    """
    # Guard condition
    if state.get("answer") == "I can answer this directly." or not state.get("retrieved_chunks"):
        state["relevance_scores"] = []
        state["needs_web_fallback"] = True  # Trigger fallback since no docs retrieved
        return state

    question = state.get("question", "")
    chunks = state.get("retrieved_chunks", [])
    scores: List[float] = []

    for idx, chunk in enumerate(chunks):
        prompt = (
            f"Is this passage relevant to answer: {question}?\n"
            f"Reply with score 0.0 to 1.0 only.\n\n"
            f"Passage: {chunk.get('text', '')}"
        )
        
        try:
            output = _call_groq(prompt, max_tokens=10)
            score = _extract_numeric_score(output)
            # Clip score between 0.0 and 1.0 for safety
            scores.append(max(0.0, min(1.0, score)))
        except Exception as err:
            # Maintain indexing alignment on error
            scores.append(0.0)

    state["relevance_scores"] = scores
    
    # Calculate average score to determine fallback need
    avg_score = sum(scores) / len(scores) if scores else 0.0
    if avg_score < 0.5:
        state["needs_web_fallback"] = True
    else:
        state["needs_web_fallback"] = False
        
    return state


def web_search_fallback(state: GraphState) -> GraphState:
    """
    Queries Tavily Web API if the local document relevance grading failed.
    
    Converts search results to matching chunk payload schema.
    If Tavily client is missing, key is unconfigured, or API fails,
    it falls back gracefully to the already retrieved local documents.
    """
    # Verify if fallback is required
    if not state.get("needs_web_fallback", False):
        return state
        
    question = state.get("question", "")
    tavily_key = os.environ.get("TAVILY_API_KEY")
    
    # Graceful check for dependencies and keys
    if TavilyClient is None or not tavily_key or "placeholder" in tavily_key.lower():
        print("Tavily client or API key is missing/invalid. Falling back to local documents.")
        state["needs_web_fallback"] = False
        return state
        
    try:
        client = TavilyClient(api_key=tavily_key)
        response = client.search(query=question, max_results=5)
        results = response.get("results", [])
        
        web_chunks = []
        for idx, item in enumerate(results):
            web_chunks.append({
                "text": item.get("content", ""),
                "source": item.get("url", "Web Search"),
                "page_number": 1,
                "score": item.get("score", 1.0),
                "chunk_index": idx,
                "file_name": "Web Search Result"
            })
            
        state["retrieved_chunks"] = web_chunks
        # Reset flag to false as search is fulfilled
        state["needs_web_fallback"] = False
        
    except Exception as tavily_err:
        print(f"Tavily search failed: {tavily_err}. Falling back to local documents.")
        state["needs_web_fallback"] = False
        
    return state


def generate_answer(state: GraphState) -> GraphState:
    """
    Generates a context-grounded response using retrieved chunks and chat history context.
    """
    # Guard condition if answer was set during classification
    if state.get("answer") == "I can answer this directly.":
        state["sources"] = []
        return state

    question = state.get("question", "")
    chunks = state.get("retrieved_chunks", [])
    history = state.get("chat_history", [])

    # Compile retrieval context
    context_str = ""
    for idx, chunk in enumerate(chunks):
        context_str += f"[Document {idx+1}] Source: {chunk.get('source', 'Unknown')}\nContent: {chunk.get('text', '')}\n\n"

    # Compile history context
    history_str = ""
    for message in history:
        role = message.get("role", "user").capitalize()
        content = message.get("content", "")
        history_str += f"{role}: {content}\n"

    # Instruction prompting
    prompt = (
        "You are EnterpriseIQ, a multi-tenant enterprise knowledge assistant.\n"
        "Generate a professional response to the user's question, fully grounded in the context provided below.\n"
        "Ensure all details are derived from the context. If the answer cannot be found in the context, "
        "reply with 'I am sorry, but I cannot find that information in the company documents.' and do not speculate.\n\n"
        f"Conversation History:\n{history_str}\n"
        f"Context:\n{context_str}\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    try:
        answer = _call_groq(prompt, temperature=0.2, max_tokens=1024)
        state["answer"] = answer
        
        # Extract source citations from retrieved chunks
        sources = sorted(list(set(
            chunk.get("source", "Unknown Source") 
            for chunk in chunks 
            if chunk.get("source")
        )))
        state["sources"] = sources
    except Exception as gen_err:
        raise NodesError(f"Generate answer step failed: {gen_err}") from gen_err
        
    return state


def check_answer(state: GraphState) -> GraphState:
    """
    Verifies that the generated answer is fully supported by the retrieved context.
    
    If the confidence score falls below 0.5, appends a disclaimer.
    """
    # Guard if answer was classified direct
    if state.get("answer") == "I can answer this directly.":
        state["confidence"] = 1.0
        return state
        
    answer = state.get("answer", "")
    chunks = state.get("retrieved_chunks", [])
    
    context_str = "\n\n".join([chunk.get("text", "") for chunk in chunks])
    
    prompt = (
        f"Is the following answer fully supported by the context? "
        f"Score 0.0 to 1.0 only (where 1.0 means fully supported and 0.0 means completely unsupported/hallucinated).\n\n"
        f"Context:\n{context_str}\n\n"
        f"Answer:\n{answer}"
    )

    try:
        output = _call_groq(prompt, max_tokens=10)
        confidence = _extract_numeric_score(output)
        
        # Clip score
        state["confidence"] = max(0.0, min(1.0, confidence))
        
        # Append disclaimer if confidence score is low
        if state["confidence"] < 0.5:
            state["answer"] += (
                "\n\nDisclaimer: This answer is generated from fallback sources and may not "
                "be fully supported by internal tenant documentation."
            )
    except Exception as check_err:
        state["confidence"] = 0.0
        state["answer"] += "\n\nDisclaimer: Answer validation checks failed. Please verify references."
        
    return state
