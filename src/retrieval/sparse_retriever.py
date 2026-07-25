"""
Sparse retrieval module for EnterpriseIQ.

Implements a BM25 sparse retriever using the rank_bm25 library. Includes methods
for building, saving, loading indices, and fetching chunk data from Qdrant to bootstrap BM25.
"""

import os
import pickle
from typing import Any, Dict, List, Optional

# Import settings for Qdrant configuration
from config.settings import settings

# Lazy import rank_bm25 and qdrant_client
try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

try:
    from qdrant_client import QdrantClient
except ImportError:
    QdrantClient = None


class SparseSearchError(Exception):
    """Base exception class for sparse retrieval errors."""
    pass


# Global singleton client to reuse connections
_qdrant_client = None


def _get_qdrant_client() -> Any:
    """Lazy-initializes and returns the Qdrant client instance."""
    global _qdrant_client
    if _qdrant_client is None:
        if QdrantClient is None:
            raise SparseSearchError(
                "qdrant-client package is not installed. Please run 'pip install qdrant-client'."
            )
        
        url = settings.QDRANT_URL
        api_key = settings.QDRANT_API_KEY
        if not url:
            raise SparseSearchError(
                "QDRANT_URL is not configured in settings. Check your environment/dotenv files."
            )
            
        try:
            _qdrant_client = QdrantClient(url=url, api_key=api_key)
        except Exception as e:
            raise SparseSearchError(f"Failed to initialize Qdrant client: {e}") from e
            
    return _qdrant_client


class BM25Retriever:
    """
    BM25-based sparse search retriever.
    
    Uses rank_bm25's BM25Okapi algorithm to score and search document chunks.
    """

    def __init__(self) -> None:
        """Initializes empty retriever structures."""
        self.bm25: Optional[Any] = None
        self.chunks: List[Dict[str, Any]] = []

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenizes text using simple whitespace split after lowercasing.
        
        Args:
            text: The text to split.
            
        Returns:
            A list of lowercase word tokens.
        """
        return text.lower().strip().split()

    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Builds the BM25 index from a list of document chunks.
        
        Args:
            chunks: A list of dictionaries matching the schema:
                    [{"text": str, "source": str, "page_number": int, "chunk_index": int}, ...]
                    
        Raises:
            SparseSearchError: If rank_bm25 package is missing or corpus is empty.
        """
        if BM25Okapi is None:
            raise SparseSearchError(
                "rank_bm25 is not installed. Please install it using 'pip install rank-bm25'."
            )
            
        if not chunks:
            raise SparseSearchError("Cannot build BM25 index from an empty list of chunks.")
            
        self.chunks = chunks
        
        # Tokenize each chunk text
        tokenized_corpus = []
        for idx, chunk in enumerate(chunks):
            if "text" not in chunk:
                raise SparseSearchError(
                    f"Chunk at index {idx} is missing the required 'text' key."
                )
            tokenized_corpus.append(self._tokenize(chunk["text"]))
            
        try:
            self.bm25 = BM25Okapi(tokenized_corpus)
        except Exception as e:
            raise SparseSearchError(f"Failed to instantiate BM25Okapi index: {e}") from e

    def search(self, query: str, top_k: int = 25) -> List[Dict[str, Any]]:
        """
        Searches the BM25 index for the top K matching chunks.
        
        Args:
            query: The search query string.
            top_k: Number of highest-scoring documents to return.
            
        Returns:
            A list of result dictionaries structured as:
            {
                "text": str,
                "source": str,
                "page_number": int,
                "score": float,
                "chunk_index": int
            }
            
        Raises:
            SparseSearchError: If the index has not been built or loaded.
        """
        if self.bm25 is None or not self.chunks:
            raise SparseSearchError(
                "BM25 index is not initialized. Build or load an index first."
            )
            
        if not query or not query.strip():
            return []
            
        # Tokenize query in the exact same manner as corpus
        tokenized_query = self._tokenize(query)
        
        try:
            # Score all documents in index
            scores = self.bm25.get_scores(tokenized_query)
        except Exception as score_err:
            raise SparseSearchError(f"Error computing BM25 scores: {score_err}") from score_err
            
        # Combine chunks with scores
        results = []
        for idx, chunk in enumerate(self.chunks):
            results.append({
                "text": chunk.get("text", ""),
                "source": chunk.get("source", ""),
                "page_number": chunk.get("page_number", 1),
                "score": float(scores[idx]),
                "chunk_index": chunk.get("chunk_index", 0)
            })
            
        # Sort descending by score and slice to top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def save_index(self, path: str) -> None:
        """
        Saves the current BM25 index and chunk metadata to a file using pickle.
        
        Args:
            path: Target file path to write to.
            
        Raises:
            SparseSearchError: If index is not initialized or writing fails.
        """
        if self.bm25 is None or not self.chunks:
            raise SparseSearchError("Cannot save an uninitialized BM25 index.")
            
        try:
            # Create directories if needed
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            
            data = {
                "bm25": self.bm25,
                "chunks": self.chunks
            }
            with open(path, "wb") as f:
                pickle.dump(data, f)
        except Exception as save_err:
            raise SparseSearchError(f"Failed to save BM25 index to path '{path}': {save_err}") from save_err

    def load_index(self, path: str) -> None:
        """
        Loads a saved BM25 index and chunk metadata from a file.
        
        Args:
            path: File path to load the index from.
            
        Raises:
            SparseSearchError: If loading or unpickling fails.
        """
        if not os.path.exists(path):
            raise SparseSearchError(f"BM25 index file not found at path '{path}'.")
            
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
                
            if not isinstance(data, dict) or "bm25" not in data or "chunks" not in data:
                raise SparseSearchError("Invalid index file format.")
                
            self.bm25 = data["bm25"]
            self.chunks = data["chunks"]
        except Exception as load_err:
            raise SparseSearchError(f"Failed to load BM25 index from '{path}': {load_err}") from load_err


def build_bm25_from_qdrant(tenant_id: str) -> BM25Retriever:
    """
    Fetches all ingested chunks for a tenant from Qdrant and constructs a BM25Retriever.
    
    Args:
        tenant_id: The tenant identifier (determines collection namespace).
        
    Returns:
        An initialized BM25Retriever instance populated with the tenant's data.
        
    Raises:
        SparseSearchError: If fetching data from Qdrant or building index fails.
    """
    client = _get_qdrant_client()
    
    # 1. Verify Qdrant collection exists
    try:
        try:
            exists = client.collection_exists(collection_name=tenant_id)
        except Exception:
            try:
                client.get_collection(collection_name=tenant_id)
                exists = True
            except Exception:
                exists = False
                
        if not exists:
            raise SparseSearchError(f"No ingested collection found in Qdrant for tenant '{tenant_id}'.")
            
    except Exception as coll_err:
        if isinstance(coll_err, SparseSearchError):
            raise coll_err
        raise SparseSearchError(f"Failed checking collection status for tenant '{tenant_id}': {coll_err}") from coll_err

    # 2. Scroll through all points in the collection to retrieve texts and metadata
    points: List[Any] = []
    next_offset = None
    
    try:
        while True:
            # We fetch payload data but exclude the vector values to optimize payload network transfer
            scroll_result, next_offset = client.scroll(
                collection_name=tenant_id,
                with_payload=True,
                with_vectors=False,
                limit=100,
                offset=next_offset
            )
            points.extend(scroll_result)
            if not next_offset:
                break
    except Exception as scroll_err:
        raise SparseSearchError(
            f"Failed scrolling points for collection '{tenant_id}': {scroll_err}"
        ) from scroll_err

    # 3. Format points into chunk schemas for the retriever
    chunks: List[Dict[str, Any]] = []
    for point in points:
        payload = point.payload or {}
        chunks.append({
            "text": payload.get("text", ""),
            "source": payload.get("source", ""),
            "page_number": payload.get("page_number", 1),
            "chunk_index": payload.get("chunk_index", 0),
            "file_name": payload.get("file_name", "")
        })
        
    if not chunks:
        raise SparseSearchError(f"Qdrant collection for tenant '{tenant_id}' contains no text records.")

    # 4. Construct and compile the retriever index
    retriever = BM25Retriever()
    retriever.build_index(chunks)
    
    return retriever
