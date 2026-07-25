"""
Embeddings generation module for EnterpriseIQ.

Interface to Cohere's Embed v3 API (embed-english-v3.0). Generates dense vectors
for document chunks during ingestion (using input_type="search_document") and for
user queries during retrieval (using input_type="search_query"). Supports batching and retry logic.
"""

import time
from typing import Any, List

# Import settings to access COHERE_API_KEY
from config.settings import settings

# Lazy import cohere to avoid import-time crashes if python cohere SDK is not installed
try:
    import cohere
except ImportError:
    cohere = None


class EmbedderError(Exception):
    """Base exception class for embedder errors."""
    pass


class InvalidQueryError(EmbedderError):
    """Raised when query input is empty or invalid."""
    pass


# Global singleton client to reuse connections
_cohere_client = None


def _get_cohere_client() -> Any:
    """Lazy-initializes and returns the Cohere client instance."""
    global _cohere_client
    if _cohere_client is None:
        if cohere is None:
            raise EmbedderError(
                "cohere package is not installed. Please run 'pip install cohere'."
            )
        
        api_key = settings.COHERE_API_KEY
        if not api_key:
            raise EmbedderError(
                "COHERE_API_KEY is not configured in settings. Check your environment/dotenv files."
            )
            
        try:
            # Instantiates the Cohere client using the api key from configuration
            _cohere_client = cohere.Client(api_key)
        except Exception as e:
            raise EmbedderError(f"Failed to initialize Cohere client: {e}") from e
            
    return _cohere_client


def embed_chunks(chunks: List[str]) -> List[List[float]]:
    """
    Generates embedding vectors for a list of text chunks using Cohere's embed-english-v3.0.
    
    Batches input chunks into groups of 96 (limit for Cohere's free tier) and implements
    a retry loop (3 retries with a 2-second delay) to handle transient API failures.
    
    Args:
        chunks: List of text chunk strings to embed.
        
    Returns:
        A list of embedding vectors, where each vector is a list of floats.
        
    Raises:
        EmbedderError: If embedding generation fails after retries.
    """
    if not chunks:
        return []
        
    client = _get_cohere_client()
    batch_size = 96
    all_embeddings: List[List[float]] = []
    
    # Process text chunks in batch slices of size 96
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        
        retries = 3
        delay = 2.0
        batch_embeddings = None
        
        # Retry loop for API robustness
        for attempt in range(retries + 1):
            try:
                response = client.embed(
                    texts=batch,
                    model="embed-english-v3.0",
                    input_type="search_document"
                )
                
                # Extract embeddings safely handling varied SDK response attributes
                if hasattr(response, "embeddings"):
                    emb_attr = response.embeddings
                    # Cohere's new SDK versions return an object with a '.float' or '.float_' list
                    if hasattr(emb_attr, "float_") and emb_attr.float_:
                        batch_embeddings = emb_attr.float_
                    elif hasattr(emb_attr, "float") and emb_attr.float:
                        batch_embeddings = emb_attr.float
                    else:
                        batch_embeddings = emb_attr
                else:
                    raise EmbedderError("API response did not contain embeddings property.")
                    
                break  # Successful API call, escape the retry loop
                
            except Exception as e:
                # If we have attempts left, wait and retry; otherwise raise error
                if attempt < retries:
                    time.sleep(delay)
                else:
                    raise EmbedderError(
                        f"Failed to generate embeddings for batch {i//batch_size} after {retries} retries. Error: {e}"
                    ) from e
                    
        if batch_embeddings:
            all_embeddings.extend(batch_embeddings)
            
    return all_embeddings


def embed_query(query: str) -> List[float]:
    """
    Generates a single embedding vector for a search query using Cohere's embed-english-v3.0.
    
    Uses input_type="search_query" to align with Cohere's recommendation for retrieval-time tasks.
    
    Args:
        query: The search query string.
        
    Returns:
        An embedding vector (list of floats).
        
    Raises:
        InvalidQueryError: If the query is empty or invalid.
        EmbedderError: If the API fails after retries.
    """
    if not query or not query.strip():
        raise InvalidQueryError("Query string cannot be empty.")
        
    client = _get_cohere_client()
    retries = 3
    delay = 2.0
    
    # Retry loop for retrieval reliability
    for attempt in range(retries + 1):
        try:
            response = client.embed(
                texts=[query],
                model="embed-english-v3.0",
                input_type="search_query"
            )
            
            if hasattr(response, "embeddings"):
                emb_attr = response.embeddings
                if hasattr(emb_attr, "float_") and emb_attr.float_:
                    query_embeddings = emb_attr.float_
                elif hasattr(emb_attr, "float") and emb_attr.float:
                    query_embeddings = emb_attr.float
                else:
                    query_embeddings = emb_attr
            else:
                raise EmbedderError("API response did not contain embeddings property.")
                
            if not query_embeddings or len(query_embeddings) == 0:
                raise EmbedderError("Generated embedding is empty.")
                
            return query_embeddings[0]
            
        except Exception as e:
            if attempt < retries:
                time.sleep(delay)
            else:
                raise EmbedderError(
                    f"Failed to generate query embedding after {retries} retries. Error: {e}"
                ) from e
                
    # Fallback return in case loop completes unexpectedly
    raise EmbedderError("Embedding process exited without returning vector data.")
