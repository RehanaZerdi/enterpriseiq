"""
Reranker module for EnterpriseIQ.

Loads a CrossEncoder model at the module level to avoid instantiation overhead,
re-ranks retrieved chunks based on their semantic relevance to the query, and
returns the top-k highest-scoring documents.
"""

from typing import Any, Dict, List

# Try importing sentence_transformers. Use fallback flag to handle environments
# where the dependency is missing at initialization time without crashing import.
try:
    from sentence_transformers import CrossEncoder
    _has_deps = True
except ImportError:
    CrossEncoder = None
    _has_deps = False


class RerankerError(Exception):
    """Base exception class for reranking errors."""
    pass


# Instantiate model at the module level to ensure it loads into memory only once.
# In production, this prevents heavy weights reload overhead on subsequent requests.
model = None
if _has_deps:
    try:
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
    except Exception as e:
        # Prevent crash if model download or CUDA initialization fails during import
        pass


def rerank(query: str, chunks: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Reranks the document chunks based on semantic match with the search query.
    
    Uses the cross-encoder/ms-marco-MiniLM-L-6-v2 model to calculate a pairwise
    similarity score for each [query, document] pair, returning the sorted top_k results.
    
    Args:
        query: The user search query string.
        chunks: List of document chunk dictionaries containing at least a "text" key.
        top_k: Number of highest-reranked chunks to return.
        
    Returns:
        A list of new chunk dictionaries containing all original metadata fields
        along with a "rerank_score" key, sorted in descending order of the score.
        
    Raises:
        RerankerError: If sentence-transformers is missing or prediction fails.
    """
    # 1. Handle empty inputs gracefully
    if not chunks:
        return []
        
    if not query or not query.strip():
        # If query is empty, return original chunks with zero rerank score
        return [
            {**chunk, "rerank_score": 0.0} 
            for chunk in chunks[:top_k]
        ]
        
    # 2. Check model load status
    if model is None:
        raise RerankerError(
            "CrossEncoder model is not initialized. Please ensure 'sentence-transformers' "
            "is installed: 'pip install sentence-transformers'."
        )
        
    # 3. Build query-chunk text pairs for the cross-encoder input
    pairs: List[List[str]] = []
    for idx, chunk in enumerate(chunks):
        if "text" not in chunk:
            raise RerankerError(
                f"Missing required 'text' key in chunk at index {idx} during reranking."
            )
        pairs.append([query, chunk["text"]])
        
    # 4. Predict pairwise relevance scores in batches of 16
    try:
        # CrossEncoder scoring calculates joint attention over query and text
        scores = model.predict(pairs, batch_size=16)
    except Exception as pred_err:
        raise RerankerError(f"CrossEncoder prediction failed: {pred_err}") from pred_err
        
    # 5. Attach scores to new copies of the chunk dictionaries
    reranked_chunks: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        new_chunk = dict(chunk)
        # Convert numpy float or float32 output to native python float
        new_chunk["rerank_score"] = float(scores[idx])
        reranked_chunks.append(new_chunk)
        
    # 6. Sort by rerank score descending and slice to top_k
    reranked_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
    
    return reranked_chunks[:top_k]
