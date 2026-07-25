"""
Output Guardrails module for EnterpriseIQ.

Scans generated answers for factual grounding (hallucination checks) and verifies
that the document citations in the text are present in the retrieved context.
"""

import os
import re
from typing import Any, Dict, List

# Import settings for Groq client access
from config.settings import settings

# Lazy import Groq to prevent startup failure
try:
    from groq import Groq
except ImportError:
    Groq = None


class OutputGuardrailError(Exception):
    """Base exception class for output guardrail failures."""
    pass


# Global singleton client to reuse connections
_groq_client = None


def _get_groq_client() -> Any:
    """Lazy-initializes and returns the Groq client instance."""
    global _groq_client
    if _groq_client is None:
        if Groq is None:
            raise OutputGuardrailError(
                "groq package is not installed. Please install it using 'pip install groq'."
            )
            
        api_key = settings.GROQ_API_KEY
        if not api_key:
            api_key = os.environ.get("GROQ_API_KEY", "")
            
        if not api_key:
            raise OutputGuardrailError(
                "GROQ_API_KEY is not configured in settings. Check your environment/dotenv files."
            )
            
        try:
            _groq_client = Groq(api_key=api_key)
        except Exception as e:
            raise OutputGuardrailError(f"Failed to initialize Groq client: {e}") from e
            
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
        raise OutputGuardrailError(f"Groq API call in Output Guardrail failed: {e}") from e


def _extract_numeric_score(llm_output: str) -> float:
    """Parses a float score from raw LLM textual output using regular expressions."""
    match = re.search(r"[-+]?\d*\.\d+|\d+", llm_output)
    if match:
        try:
            return float(match.group(0))
        except ValueError:
            return 0.0
    return 0.0


def check_output(answer: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluates a generated answer for factual grounding and citation validity.
    
    Args:
        answer: The text of the generated answer.
        chunks: The list of candidate chunk dictionaries used for context.
        
    Returns:
        A dictionary containing:
        {
            "is_grounded": bool,            # True if faithfulness_score > 0.6
            "faithfulness_score": float,     # Core score 0.0 to 1.0
            "verified_citations": List[str],  # Verified file names cited
            "unverified_citations": List[str] # Unverified citations found
        }
        
    Raises:
        OutputGuardrailError: If the LLM verification process fails.
    """
    if not answer or not answer.strip():
        return {
            "is_grounded": False,
            "faithfulness_score": 0.0,
            "verified_citations": [],
            "unverified_citations": []
        }

    # ---------------------------------------------------------
    # Check 1: Faithfulness/Hallucination Check (Groq)
    # ---------------------------------------------------------
    chunks_text = "\n\n".join([c.get("text", "") for c in chunks])
    
    prompt = (
        f"Is this answer fully supported by the provided context? "
        f"Context: {chunks_text}\n"
        f"Answer: {answer}\n"
        f"Reply with score 0.0 to 1.0 only."
    )
    
    try:
        output = _call_groq(prompt)
        faithfulness_score = _extract_numeric_score(output)
        # Clip score
        faithfulness_score = max(0.0, min(1.0, faithfulness_score))
    except Exception as err:
        raise OutputGuardrailError(f"Hallucination check validation failed: {err}") from err

    # ---------------------------------------------------------
    # Check 2: Citation Grounding Check
    # ---------------------------------------------------------
    verified_citations: List[str] = []
    unverified_citations: List[str] = []
    
    # Compile a list of valid document basenames and source paths in chunks
    valid_filenames = set()
    for chunk in chunks:
        if chunk.get("file_name"):
            valid_filenames.add(chunk["file_name"])
        if chunk.get("source"):
            valid_filenames.add(os.path.basename(chunk["source"]))
            
    # Check explicit occurrences of actual filenames in the text
    for filename in valid_filenames:
        if filename in answer:
            verified_citations.append(filename)

    # Check for index-based citations e.g. "Document X"
    doc_matches = re.findall(r"Document\s+(\d+)", answer, re.IGNORECASE)
    for match in doc_matches:
        idx = int(match)
        # Convert index to 0-based
        if 1 <= idx <= len(chunks):
            associated_chunk = chunks[idx - 1]
            associated_filename = associated_chunk.get("file_name") or os.path.basename(associated_chunk.get("source", ""))
            if associated_filename not in verified_citations:
                verified_citations.append(associated_filename)
        else:
            unverified_citations.append(f"Document {idx}")

    # Check for generic document extensions mentioned that aren't in our valid chunks list
    unverified_files = re.findall(r"[\w-]+\.(?:pdf|docx|txt)", answer, re.IGNORECASE)
    for u_file in unverified_files:
        if u_file not in valid_filenames and u_file not in unverified_citations:
            unverified_citations.append(u_file)

    is_grounded = faithfulness_score > 0.6

    return {
        "is_grounded": is_grounded,
        "faithfulness_score": faithfulness_score,
        "verified_citations": sorted(list(set(verified_citations))),
        "unverified_citations": sorted(list(set(unverified_citations)))
    }
