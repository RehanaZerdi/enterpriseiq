"""
HyDE (Hypothetical Document Embeddings) module for EnterpriseIQ.

Generates a hypothetical answer to the user's query using Groq's Llama 3.1 8B.
This hypothetical answer is used as the embedding query to improve dense retrieval performance.
"""

from typing import Any

# Import config settings for Groq credentials
from config.settings import settings

# Lazy import groq library to prevent startup failure if package is not installed
try:
    from groq import Groq
except ImportError:
    Groq = None


class HydeError(Exception):
    """Base exception class for HyDE errors."""
    pass


# Global singleton client to reuse connections
_groq_client = None


def _get_groq_client() -> Any:
    """Lazy-initializes and returns the Groq client instance."""
    global _groq_client
    if _groq_client is None:
        if Groq is None:
            raise HydeError(
                "groq package is not installed. Please install it using 'pip install groq'."
            )
            
        api_key = settings.GROQ_API_KEY
        if not api_key:
            raise HydeError(
                "GROQ_API_KEY is not configured in settings. Check your environment/dotenv files."
            )
            
        try:
            _groq_client = Groq(api_key=api_key)
        except Exception as e:
            raise HydeError(f"Failed to initialize Groq client: {e}") from e
            
    return _groq_client


def generate_hypothetical_answer(query: str) -> str:
    """
    Generates a hypothetical factual answer to a user's question using Groq.
    
    This hypothetical document mimics the phrasing and structure of expected corpus
    documents (e.g. HR policies), improving semantic similarity mapping during retrieval.
    
    Args:
        query: The user search query string.
        
    Returns:
        The generated hypothetical answer string.
        
    Raises:
        HydeError: If API communication or client initialization fails.
    """
    if not query or not query.strip():
        return ""
        
    client = _get_groq_client()
    
    prompt = (
        f"Generate a brief factual answer to this question as if from an HR policy document. "
        f"Question: {query}. Answer in 2-3 sentences only."
    )
    
    try:
        # Request completion from Groq using Llama 3.1 8B
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            # Use low temperature to restrict creative hallucinations and yield factual, policy-like wording
            temperature=0.0,
            max_tokens=150
        )
        
        # Extract and strip response text
        hypothetical_answer = completion.choices[0].message.content
        if not hypothetical_answer:
            raise HydeError("Groq returned an empty response content.")
            
        return hypothetical_answer.strip()
        
    except Exception as api_err:
        raise HydeError(f"Groq API call failed during HyDE generation: {api_err}") from api_err
