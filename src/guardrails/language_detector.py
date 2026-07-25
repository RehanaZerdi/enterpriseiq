"""
Language Detector module for EnterpriseIQ.

Features language detection utilities (supporting English and Hindi classification)
and helper methods to generate language-specific system response instructions.
"""

# Try importing langdetect libraries; fallback gracefully if not installed
try:
    from langdetect import detect
    from langdetect.lang_detect_exception import LangDetectException
except ImportError:
    detect = None
    LangDetectException = Exception


class LanguageDetectorError(Exception):
    """Base exception class for language detection errors."""
    pass


def detect_language(text: str) -> str:
    """
    Detects if the input text language is English, Hindi, or unknown.
    
    Args:
        text: Input text string.
        
    Returns:
        "en" for English, "hi" for Hindi, otherwise "unknown".
    """
    if not text or not text.strip():
        return "unknown"
        
    if detect is None:
        raise LanguageDetectorError(
            "langdetect package is not installed. Please run 'pip install langdetect'."
        )
        
    try:
        # Perform language detection
        lang = detect(text)
        
        # Standardize returns to target sets
        if lang == "hi":
            return "hi"
        elif lang == "en":
            return "en"
        else:
            return "unknown"
            
    except LangDetectException:
        # Gracefully swallow langdetect errors (e.g. text containing only numbers/punctuation)
        return "unknown"
    except Exception as e:
        # Capture other runtime issues
        return "unknown"


def get_response_language_instruction(detected_lang: str) -> str:
    """
    Generates LLM instruction directives based on a detected language tag.
    
    Args:
        detected_lang: Language code string ("en", "hi", "unknown").
        
    Returns:
        An instruction string directing the LLM's response output language.
    """
    lang_normalized = detected_lang.lower().strip()
    
    if lang_normalized == "hi":
        return "Respond in Hindi language."
    elif lang_normalized == "en":
        return "Respond in English language."
    else:
        # Default fallback to English for system stability
        return "Respond in English language."
