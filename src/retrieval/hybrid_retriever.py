"""
Hybrid retrieval module for EnterpriseIQ.

Combines dense vector search (Qdrant) and sparse search (BM25) results using
Reciprocal Rank Fusion (RRF), then refines findings via a CrossEncoder reranker.
"""

from typing import Any, Dict, List

# Import retrieval subsystems
from src.retrieval.dense_retriever import dense_search
from src.retrieval.sparse_retriever import build_bm25_from_qdrant
from src.retrieval.reranker import rerank


class HybridRetrievalError(Exception):
    """Base exception class for hybrid retrieval errors."""
    pass


def hybrid_search(query: str, tenant_id: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Executes a hybrid search combining dense retrieval, sparse BM25, RRF, and CrossEncoder rerank.
    
    Args:
        query: The user search query string.
        tenant_id: The tenant identifier (determines collection namespace).
        top_k: Number of final reranked chunks to return.
        
    Returns:
        A list of top_k reranked chunk dictionaries containing:
        {
            "text": str,
            "source": str,
            "page_number": int,
            "score": float,         # Original score
            "chunk_index": int,
            "rrf_score": float,     # Reciprocal Rank Fusion score
            "rerank_score": float   # Final cross-encoder score
        }
        
    Raises:
        HybridRetrievalError: If retrieval or ranking subprocesses fail.
    """
    if not query or not query.strip():
        return []
        
    try:
        # 1. Retrieve candidate chunks using dense search (top 25)
        try:
            dense_results = dense_search(query, tenant_id, top_k=25)
        except Exception as dense_err:
            raise HybridRetrievalError(f"Dense retriever step failed: {dense_err}") from dense_err
            
        # 2. Bootstrap BM25 retriever using current documents indexed in Qdrant
        try:
            bm25 = build_bm25_from_qdrant(tenant_id)
        except Exception as bm25_build_err:
            raise HybridRetrievalError(
                f"Failed building BM25 index from Qdrant data: {bm25_build_err}"
            ) from bm25_build_err
            
        # 3. Retrieve candidate chunks using sparse BM25 search (top 25)
        try:
            sparse_results = bm25.search(query, top_k=25)
        except Exception as sparse_err:
            raise HybridRetrievalError(f"Sparse retriever search step failed: {sparse_err}") from sparse_err
            
        # 4. Combine results using Reciprocal Rank Fusion (RRF)
        # RRF formula: score = sum(1 / (rank + 60))
        # This gives high credit to chunks present in top ranks of both lists.
        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}
        
        # Process dense rank list
        for rank_idx, doc in enumerate(dense_results):
            text = doc["text"]
            # rank is 1-based (rank_idx + 1)
            rank = rank_idx + 1
            rrf_scores[text] = rrf_scores.get(text, 0.0) + (1.0 / (rank + 60))
            if text not in chunk_map:
                chunk_map[text] = doc
                
        # Process sparse rank list
        for rank_idx, doc in enumerate(sparse_results):
            text = doc["text"]
            rank = rank_idx + 1
            rrf_scores[text] = rrf_scores.get(text, 0.0) + (1.0 / (rank + 60))
            if text not in chunk_map:
                chunk_map[text] = doc
                
        # 5. Deduplicate and collect the fused chunks
        combined_chunks: List[Dict[str, Any]] = []
        for text, score in rrf_scores.items():
            doc_copy = dict(chunk_map[text])
            doc_copy["rrf_score"] = score
            combined_chunks.append(doc_copy)
            
        # 6. Sort by rrf_score descending and extract the top 30 candidates
        combined_chunks.sort(key=lambda x: x["rrf_score"], reverse=True)
        top_30_chunks = combined_chunks[:30]
        
        # 7. Apply CrossEncoder reranker to narrow down candidates to top_k
        try:
            final_results = rerank(query, top_30_chunks, top_k=top_k)
        except Exception as rerank_err:
            raise HybridRetrievalError(f"Reranking step failed: {rerank_err}") from rerank_err
            
        return final_results
        
    except Exception as e:
        if isinstance(e, HybridRetrievalError):
            raise e
        raise HybridRetrievalError(f"Unexpected error during hybrid search execution: {e}") from e
