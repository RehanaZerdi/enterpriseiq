"""
Document ingestion pipeline for EnterpriseIQ.

Orchestrates the entire document parsing flow:
1. Loads text using the document loader.
2. Chunks the extracted text.
3. Redacts any sensitive PII.
4. Generates dense embeddings.
5. Indexes and stores vectors and payloads into a tenant-specific Qdrant collection.
"""

import os
import uuid
from typing import Any, Dict, List

# Imports from other ingestion modules
from src.ingestion.loader import load_document
from src.ingestion.chunker import chunk_documents
from src.ingestion.pii_redactor import redact_chunks
from src.ingestion.embedder import embed_chunks
from config.settings import settings

# Lazy load qdrant_client to avoid import-time crashes if packages are missing
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct
except ImportError:
    QdrantClient = None
    Distance = None
    VectorParams = None
    PointStruct = None


class PipelineError(Exception):
    """Base exception for ingestion pipeline errors."""
    pass


class QdrantStorageError(PipelineError):
    """Raised when interaction with Qdrant fails."""
    pass


# Global singleton client to reuse connections
_qdrant_client = None


def _get_qdrant_client() -> Any:
    """Lazy-initializes the QdrantClient using settings."""
    global _qdrant_client
    if _qdrant_client is None:
        if QdrantClient is None:
            raise PipelineError(
                "qdrant-client package is not installed. Please install it using 'pip install qdrant-client'."
            )
        
        url = settings.QDRANT_URL
        api_key = settings.QDRANT_API_KEY
        if not url:
            raise PipelineError(
                "QDRANT_URL is not configured in settings. Check your env variables."
            )
            
        try:
            # Instantiate QdrantClient for tenant isolation storage
            _qdrant_client = QdrantClient(url=url, api_key=api_key)
        except Exception as e:
            raise PipelineError(f"Failed to initialize Qdrant client: {e}") from e
            
    return _qdrant_client


def ingest_document(file_path: str, tenant_id: str, version: str) -> Dict[str, Any]:
    """
    Ingests a single document through loading, chunking, PII redaction, embedding, and Qdrant storage.
    
    Args:
        file_path: Path of the document to ingest.
        tenant_id: Tenant identifier, used to isolate data by Qdrant collection.
        version: Version string for tracking changes (e.g. "1.0.0").
        
    Returns:
        A summary dictionary:
        {
            "chunks_stored": int,
            "pii_redacted_count": int,
            "tenant_id": str,
            "file_name": str,
            "version": str,
            "status": str
        }
        
    Raises:
        PipelineError: If any stage of the loading, chunking, or embedding pipeline fails.
        QdrantStorageError: If creation of collection or points insertion in Qdrant fails.
    """
    if not os.path.exists(file_path):
        raise PipelineError(f"Document ingestion failed: File not found at '{file_path}'")
        
    file_name = os.path.basename(file_path)
    
    try:
        # Step 1: Parse and load document pages/sections
        loaded_docs = load_document(file_path)
        
        # Step 2: Split text into chunks
        chunks = chunk_documents(loaded_docs)
        if not chunks:
            return {
                "chunks_stored": 0,
                "pii_redacted_count": 0,
                "tenant_id": tenant_id,
                "file_name": file_name,
                "version": version,
                "status": "skipped_empty"
            }
            
        # Step 3: Redact sensitive PII from text chunks
        redacted_chunks = redact_chunks(chunks)
        
        # Step 4: Extract text blocks for embedding generation
        texts_to_embed = [chunk["text"] for chunk in redacted_chunks]
        
        # Step 5: Embed text chunks via Cohere
        embeddings = embed_chunks(texts_to_embed)
        
        if len(embeddings) != len(redacted_chunks):
            raise PipelineError(
                f"Embedding count mismatch. Chunks: {len(redacted_chunks)}, Embeddings: {len(embeddings)}"
            )
            
        # Step 6: Connect to Qdrant and upsert vectors
        client = _get_qdrant_client()
        
        # Ensure collection exists for the tenant (isolation)
        # Cohere English Embed v3 produces 1024 dimension vectors.
        try:
            collection_exists = client.collection_exists(collection_name=tenant_id)
        except Exception:
            # Fallback check if collection_exists API is not available on legacy client
            try:
                client.get_collection(collection_name=tenant_id)
                collection_exists = True
            except Exception:
                collection_exists = False
                
        if not collection_exists:
            try:
                client.create_collection(
                    collection_name=tenant_id,
                    vectors_config=VectorParams(size=1024, distance=Distance.COSINE)
                )
            except Exception as coll_err:
                raise QdrantStorageError(
                    f"Failed to create Qdrant collection for tenant '{tenant_id}': {coll_err}"
                ) from coll_err
                
        # Prepare vector points with metadata payload
        points = []
        pii_redacted_count = 0
        
        for idx, chunk in enumerate(redacted_chunks):
            vector = embeddings[idx]
            pii_count = chunk.get("pii_entities_found", 0)
            pii_redacted_count += pii_count
            
            # Formulate storage schema payload
            payload = {
                "text": chunk["text"],
                "source": file_path,
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"],
                "tenant_id": tenant_id,
                "version": version,
                "file_name": file_name
            }
            
            # Use deterministic UUID generation based on file name and chunk index to avoid duplicates
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{tenant_id}_{file_name}_{idx}"))
            
            points.append(
                PointStruct(id=point_id, vector=vector, payload=payload)
            )
            
        # Upsert points into Qdrant
        try:
            client.upsert(
                collection_name=tenant_id,
                points=points
            )
        except Exception as upsert_err:
            raise QdrantStorageError(
                f"Failed to upsert points to Qdrant collection '{tenant_id}': {upsert_err}"
            ) from upsert_err
            
        return {
            "chunks_stored": len(points),
            "pii_redacted_count": pii_redacted_count,
            "tenant_id": tenant_id,
            "file_name": file_name,
            "version": version,
            "status": "success"
        }
        
    except Exception as e:
        if isinstance(e, (PipelineError, QdrantStorageError)):
            raise e
        raise PipelineError(f"Unexpected error in ingestion pipeline: {e}") from e
