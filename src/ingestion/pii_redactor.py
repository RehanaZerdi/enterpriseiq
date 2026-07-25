"""
PII Redaction module for EnterpriseIQ.

Uses Microsoft Presidio Analyzer and Anonymizer to scan text for sensitive entities
such as names, phone numbers, email addresses, and Indian national identifiers (Aadhaar, PAN),
replacing them with standardized redaction tokens.
"""

from typing import Any, Dict, List

# Lazy import patterns to avoid hard startup crashes when packages or spaCy models
# are missing. Instead, we raise clear runtime instructions for the operator.
try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig
except ImportError:
    AnalyzerEngine = None
    AnonymizerEngine = None
    OperatorConfig = None


class PiiRedactorError(Exception):
    """Base exception class for PII redaction errors."""
    pass


# Global singletons for the engines to avoid instantiation overhead on every function call.
_analyzer_engine = None
_anonymizer_engine = None

# Hardcoded target entities to look for, including Indian national IDs.
TARGET_ENTITIES = ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "IN_AADHAAR", "IN_PAN", "LOCATION"]


def _get_analyzer() -> Any:
    """Lazy-initializes and returns the Presidio AnalyzerEngine."""
    global _analyzer_engine
    if _analyzer_engine is None:
        if AnalyzerEngine is None:
            raise PiiRedactorError(
                "presidio-analyzer is not installed. Please run 'pip install presidio-analyzer'."
            )
        try:
            # This defaults to the 'en' spacy model (e.g. en_core_web_lg or en_core_web_sm)
            _analyzer_engine = AnalyzerEngine()
        except Exception as e:
            raise PiiRedactorError(
                f"Failed to initialize Presidio AnalyzerEngine: {e}. "
                "Ensure a spaCy language package is installed (e.g. 'python -m spacy download en_core_web_sm')."
            ) from e
    return _analyzer_engine


def _get_anonymizer() -> Any:
    """Lazy-initializes and returns the Presidio AnonymizerEngine."""
    global _anonymizer_engine
    if _anonymizer_engine is None:
        if AnonymizerEngine is None:
            raise PiiRedactorError(
                "presidio-anonymizer is not installed. Please run 'pip install presidio-anonymizer'."
            )
        try:
            _anonymizer_engine = AnonymizerEngine()
        except Exception as e:
            raise PiiRedactorError(f"Failed to initialize Presidio AnonymizerEngine: {e}") from e
    return _anonymizer_engine


def redact_pii(text: str) -> Dict[str, Any]:
    """
    Scans text for PII entities and replaces them with standardized redaction tokens.
    
    Args:
        text: The raw input text.
        
    Returns:
        A dictionary containing:
        {
            "redacted_text": str,  # The text with replaced PII markers
            "entities_found": int,  # Number of PII occurrences detected
            "entity_types": List[str]  # Sorted list of unique PII types found
        }
        
    Raises:
        PiiRedactorError: If analysis or anonymization fails.
    """
    if not text or not text.strip():
        return {
            "redacted_text": text,
            "entities_found": 0,
            "entity_types": []
        }
        
    try:
        analyzer = _get_analyzer()
        anonymizer = _get_anonymizer()
        
        # 1. Analyze: scan for specific target PII entity types
        analysis_results = analyzer.analyze(
            text=text, 
            language="en", 
            entities=TARGET_ENTITIES
        )
        
        # Define operators to swap values with custom redaction tokens
        # Customizing names to match user specs: e.g., PHONE_NUMBER -> [REDACTED_PHONE]
        operators = {
            "PERSON": OperatorConfig("replace", {"new_value": "[REDACTED_PERSON]"}),
            "PHONE_NUMBER": OperatorConfig("replace", {"new_value": "[REDACTED_PHONE]"}),
            "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "[REDACTED_EMAIL]"}),
            "IN_AADHAAR": OperatorConfig("replace", {"new_value": "[REDACTED_AADHAAR]"}),
            "IN_PAN": OperatorConfig("replace", {"new_value": "[REDACTED_PAN]"}),
            "LOCATION": OperatorConfig("replace", {"new_value": "[REDACTED_LOCATION]"})
        }
        
        # Safety fallback: map any unmapped entities that might have slipped through
        for result in analysis_results:
            if result.entity_type not in operators:
                operators[result.entity_type] = OperatorConfig(
                    "replace", 
                    {"new_value": f"[REDACTED_{result.entity_type}]"}
                )
                
        # 2. Anonymize: replace PII chunks with defined tokens
        anonymized_result = anonymizer.anonymize(
            text=text,
            analyzer_results=analysis_results,
            operators=operators
        )
        
        # Calculate distinct set of detected types
        entity_types = sorted(list(set(res.entity_type for res in analysis_results)))
        
        return {
            "redacted_text": anonymized_result.text,
            "entities_found": len(analysis_results),
            "entity_types": entity_types
        }
        
    except Exception as e:
        if isinstance(e, PiiRedactorError):
            raise e
        raise PiiRedactorError(f"PII redaction operation failed: {e}") from e


def redact_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Applies redact_pii to the 'text' field of each chunk in the list.
    
    Creates and returns new chunk dictionaries to avoid mutating inputs in-place.
    
    Args:
        chunks: List of chunk dictionaries containing a "text" key.
        
    Returns:
        List of new chunk dictionaries with PII-redacted text and added audit fields.
        
    Raises:
        PiiRedactorError: If any chunk lacks a 'text' field or redaction fails.
    """
    redacted_chunks: List[Dict[str, Any]] = []
    
    for idx, chunk in enumerate(chunks):
        if "text" not in chunk:
            raise PiiRedactorError(
                f"Missing required 'text' key in chunk at index {idx}."
            )
            
        try:
            # Create a shallow copy of the chunk dictionary to preserve original inputs
            new_chunk = dict(chunk)
            
            # Perform PII redaction on the text field
            redaction_res = redact_pii(chunk["text"])
            
            # Update text with redacted text
            new_chunk["text"] = redaction_res["redacted_text"]
            
            # Enrich with auditing metadata
            new_chunk["pii_entities_found"] = redaction_res["entities_found"]
            new_chunk["pii_entity_types"] = redaction_res["entity_types"]
            
            redacted_chunks.append(new_chunk)
            
        except Exception as e:
            raise PiiRedactorError(
                f"Error redacting PII in chunk {idx} (file: '{chunk.get('file_name', 'unknown')}'): {e}"
            ) from e
            
    return redacted_chunks
