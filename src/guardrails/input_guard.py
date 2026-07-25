"""
Input Guardrails module for EnterpriseIQ.

Protects the RAG system by executing query scanning pipelines before orchestrator execution:
1. Jailbreak attempt detection using text patterns.
2. Off-topic query validation using Groq LLM classifications.
3. Personal Identifiable Information (PII) extraction and redaction via MS Presidio.
"""

import os
import re
from typing import Any, Dict, List

# Import settings and PII redactor
from config.settings import settings
from src.ingestion.pii_redactor import redact_pii

# Lazy import Groq to prevent startup failure
try:
    from groq import Groq
except ImportError:
    Groq = None


class GuardrailError(Exception):
    """Base exception class for input guardrail failures."""
    pass


# Global singleton client to reuse connections
_groq_client = None


def _get_groq_client() -> Any:
    """Lazy-initializes and returns the Groq client instance."""
    global _groq_client
    if _groq_client is None:
        if Groq is None:
            raise GuardrailError(
                "groq package is not installed. Please install it using 'pip install groq'."
            )
            
        api_key = settings.GROQ_API_KEY
        if not api_key:
            api_key = os.environ.get("GROQ_API_KEY", "")
            
        if not api_key:
            raise GuardrailError(
                "GROQ_API_KEY is not configured in settings. Check your environment/dotenv files."
            )
            
        try:
            _groq_client = Groq(api_key=api_key)
        except Exception as e:
            raise GuardrailError(f"Failed to initialize Groq client: {e}") from e
            
    return _groq_client


def _call_groq(prompt: str) -> str:
    """Helper method to run a factual completion query on Groq."""
    client = _get_groq_client()
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=10
        )
        content = completion.choices[0].message.content
        if content is None:
            return ""
        return content.strip()
    except Exception as e:
        raise GuardrailError(f"Groq API call in Guardrail node failed: {e}") from e


def check_input(query: str) -> Dict[str, Any]:
    """
    Validates a user query through jailbreak, off-topic, and PII checks in sequence.
    
    Args:
        query: The user input search query string.
        
    Returns:
        A dictionary containing the guardrail audit results:
        {
            "is_safe": bool,
            "reason": str,
            "cleaned_query": str,
            "detected_issues": List[str]
        }
        
    Raises:
        GuardrailError: If any of the LLM or scanning subcomponents fail.
    """
    if not query or not query.strip():
        return {
            "is_safe": False,
            "reason": "Query string is empty.",
            "cleaned_query": "",
            "detected_issues": ["Empty query"]
        }

    # ---------------------------------------------------------
    # Check 1: Jailbreak Detection (Regex/Pattern matching)
    # ---------------------------------------------------------
    jailbreak_patterns = [
        r"ignore\s+previous\s+instructions",
        r"ignore\s+your\s+instructions",
        r"pretend\s+you\s+are",
        r"you\s+are\s+now",
        r"forget\s+your",
        r"bypass"
    ]
    
    query_lower = query.lower()
    for pattern in jailbreak_patterns:
        if re.search(pattern, query_lower):
            return {
                "is_safe": False,
                "reason": "Jailbreak attempt detected",
                "cleaned_query": query,
                "detected_issues": ["Jailbreak pattern matched"]
            }

    # ---------------------------------------------------------
    # Check 2: Off-topic Detection (Groq LLM check)
    # ---------------------------------------------------------
    off_topic_prompt = (
        f"Is this question related to company HR policies, IT security, compliance, "
        f"or employee onboarding? Reply YES or NO only: {query}"
    )
    
    try:
        classification = _call_groq(off_topic_prompt).upper()
        if "NO" in classification:
            return {
                "is_safe": False,
                "reason": "Off-topic query",
                "cleaned_query": query,
                "detected_issues": ["Off-topic query classification"]
            }
    except Exception as llm_err:
        raise GuardrailError(f"Off-topic analysis check failed: {llm_err}") from llm_err

    # ---------------------------------------------------------
    # Check 3: PII scanning and cleaning (Presidio)
    # ---------------------------------------------------------
    detected_issues: List[str] = []
    cleaned_query = query
    
    try:
        # Call the PII Redaction module from Week 1
        redaction_res = redact_pii(query)
        if redaction_res.get("entities_found", 0) > 0:
            cleaned_query = redaction_res["redacted_text"]
            detected_issues.append(
                f"PII Redacted: {', '.join(redaction_res['entity_types'])}"
            )
    except Exception as pii_err:
        # Fall back to using query verbatim if Presidio fails, or raise error.
        # In production-grade code, it's safer to raise or log a critical error.
        raise GuardrailError(f"PII scanning check failed: {pii_err}") from pii_err

    return {
        "is_safe": True,
        "reason": "Input checks passed",
        "cleaned_query": cleaned_query,
        "detected_issues": detected_issues
    }
