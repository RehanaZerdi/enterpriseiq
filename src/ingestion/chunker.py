"""
Document chunking module for EnterpriseIQ.

Splits extracted document texts into smaller, overlapping chunks using LangChain's
RecursiveCharacterTextSplitter. Preserves metadata and tracks sequential chunking indices.
"""

from collections import defaultdict
from typing import Any, Dict, List

# Try importing the modern LangChain text splitter package.
# Fall back to older namespace structure if needed, or set to None to raise a clear
# runtime error instead of crashing on startup.
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:
        RecursiveCharacterTextSplitter = None


class ChunkerError(Exception):
    """Base exception class for document chunking errors."""
    pass


class InvalidParameterError(ChunkerError):
    """Raised when chunk_size or overlap parameters fail safety/logic checks."""
    pass


def chunk_documents(
    docs: List[Dict[str, Any]], 
    chunk_size: int = 512, 
    overlap: int = 50
) -> List[Dict[str, Any]]:
    """
    Splits document texts into smaller, overlapping chunks.
    
    Processes the input page-by-page to keep page numbers accurate for each chunk.
    Groups chunks by source file name to calculate sequential chunk indices and total counts.
    
    Args:
        docs: List of document dictionaries containing at least:
              {"text": str, "page_number": int, "file_name": str, "file_type": str}
        chunk_size: The maximum size of each character chunk.
        overlap: The character overlap between consecutive chunks.
        
    Returns:
        A list of chunk dictionaries, each containing:
        {
            "text": str,
            "page_number": int,
            "file_name": str,
            "file_type": str,
            "chunk_index": int,
            "total_chunks": int
        }
        
    Raises:
        ChunkerError: If dependencies are missing or input data lacks required keys.
        InvalidParameterError: If configuration values for size/overlap are invalid.
    """
    # Verify LangChain splitters package is installed
    if RecursiveCharacterTextSplitter is None:
        raise ChunkerError(
            "langchain_text_splitters is required for chunking. Please install it using "
            "'pip install langchain-text-splitters'."
        )
        
    # Validate splitter arguments
    if chunk_size <= 0:
        raise InvalidParameterError(f"chunk_size must be a positive integer. Got: {chunk_size}")
    if overlap < 0:
        raise InvalidParameterError(f"overlap must be a non-negative integer. Got: {overlap}")
    if overlap >= chunk_size:
        raise InvalidParameterError(
            f"overlap ({overlap}) must be strictly less than chunk_size ({chunk_size})."
        )
        
    # Initialize the recursive character splitter
    # This splitter uses paragraphs, newlines, spaces, and individual characters in order
    # to find the best split points without breaking words or sentences.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len
    )
    
    required_keys = {"text", "page_number", "file_name", "file_type"}
    chunks_by_file = defaultdict(list)
    
    # Process documents one by one to preserve page associations
    for doc in docs:
        # Validate data dictionary structure
        missing_keys = required_keys - doc.keys()
        if missing_keys:
            raise ChunkerError(
                f"Input document is missing required metadata keys: {missing_keys}"
            )
            
        text = doc["text"]
        if not text or not text.strip():
            # Skip empty content blocks or spacer pages
            continue
            
        # Split page content into chunk strings
        try:
            split_texts = splitter.split_text(text)
        except Exception as split_err:
            raise ChunkerError(
                f"Failed to split text for file '{doc['file_name']}' on page {doc['page_number']}: {split_err}"
            ) from split_err
            
        # Create chunk structures, grouping by filename
        for split_text in split_texts:
            chunks_by_file[doc["file_name"]].append({
                "text": split_text,
                "page_number": doc["page_number"],
                "file_name": doc["file_name"],
                "file_type": doc["file_type"]
            })
            
    final_chunks: List[Dict[str, Any]] = []
    
    # Calculate index and total count per file to ensure document-wide indexing
    # Dict insertion order is preserved in Python 3.7+, keeping file order stable.
    for file_name, chunks in chunks_by_file.items():
        total_chunks = len(chunks)
        for idx, chunk in enumerate(chunks):
            chunk["chunk_index"] = idx
            chunk["total_chunks"] = total_chunks
            final_chunks.append(chunk)
            
    return final_chunks
