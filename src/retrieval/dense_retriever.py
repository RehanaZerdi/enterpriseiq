"""
Dense retrieval module for EnterpriseIQ.

Generates dense query embeddings via Cohere and searches tenant-specific collections
in Qdrant Cloud. Enforces multi-tenant isolation via metadata filter checks.
"""

from typing import Any, Dict, List

# Import settings and embed_query function
from config.settings import settings
from src.ingestion.embedder import embed_query

# Lazy import Qdrant dependencies for robust startup error handling
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Filter, FieldCondition, MatchValue
except ImportError:
    QdrantClient = None
    Filter = None
    FieldCondition = None
    MatchValue = None


class DenseSearchError(Exception):
    """Base exception class for dense retrieval errors."""
    pass


# Global singleton client to reuse connections
_qdrant_client = None


def _get_qdrant_client() -> Any:
    """Lazy-initializes and returns the Qdrant client instance."""
    global _qdrant_client
    if _qdrant_client is None:
        if QdrantClient is None:
            raise DenseSearchError(
                "qdrant-client package is not installed. Please run 'pip install qdrant-client'."
            )
        
        url = settings.QDRANT_URL
        api_key = settings.QDRANT_API_KEY
        if not url:
            raise DenseSearchError(
                "QDRANT_URL is not configured in settings. Check your environment/dotenv files."
            )
            
        try:
            _qdrant_client = QdrantClient(url=url, api_key=api_key)
        except Exception as e:
            raise DenseSearchError(f"Failed to initialize Qdrant client: {e}") from e
            
    return _qdrant_client


def dense_search(query: str, tenant_id: str, top_k: int = 25) -> List[Dict[str, Any]]:
    """
    Searches the tenant-isolated Qdrant collection using dense vector embeddings.
    
    Generates a dense embedding for the query and executes a similarity search,
    applying defense-in-depth metadata filtering to restrict results to the specified tenant.
    
    Args:
        query: The user search query string.
        tenant_id: The tenant identifier (determines collection namespace).
        top_k: Number of highest-scoring documents to return.
        
    Returns:
        A list of result dictionaries containing:
        {
            "text": str,
            "source": str,
            "page_number": int,
            "score": float,
            "chunk_index": int
        }
        
    Raises:
        DenseSearchError: If embedding generation or vector search fails.
    """
    if not query or not query.strip():
        return []
        
    client = _get_qdrant_client()
    
    # 1. Check if the tenant's collection exists in Qdrant
    try:
        try:
            exists = client.collection_exists(collection_name=tenant_id)
        except Exception:
            # Fallback check if collection_exists API is not available on legacy client
            try:
                client.get_collection(collection_name=tenant_id)
                exists = True
            except Exception:
                exists = False
                
        if not exists:
            # Return empty list gracefully if tenant collection has not been created yet
            return []
            
    except Exception as coll_err:
        raise DenseSearchError(
            f"Failed checking collection status for tenant '{tenant_id}': {coll_err}"
        ) from coll_err

    # 2. Embed the query using the retrieval-optimized Cohere v3 mode
    try:
        query_vector = embed_query(query)
    except Exception as emb_err:
        raise DenseSearchError(f"Failed to generate query embedding: {emb_err}") from emb_err
        
    # 3. Formulate the tenant filter (defense-in-depth tenant isolation checking)
    tenant_filter = Filter(
        must=[
            FieldCondition(
                key="tenant_id",
                match=MatchValue(value=tenant_id)
            )
        ]
    )
    
    # 4. Search the collection
    try:
        search_response = client.query_points(
            collection_name=tenant_id,
            query=query_vector,
            query_filter=tenant_filter,
            limit=top_k
        )
        search_results = search_response.points
    except Exception as search_err:
        raise DenseSearchError(
            f"Qdrant vector search failed on collection '{tenant_id}': {search_err}"
        ) from search_err
        
    # 5. Format results to return standardized schema
    formatted_results: List[Dict[str, Any]] = []
    for hit in search_results:
        payload = hit.payload or {}
        formatted_results.append({
            "text": payload.get("text", ""),
            "source": payload.get("source", ""),
            "page_number": payload.get("page_number", 1),
            "score": hit.score,
            "chunk_index": payload.get("chunk_index", 0)
        })
        
    return formatted_results
