"""
Document loader module for EnterpriseIQ.

Supports loading PDF, DOCX, and TXT files, extracting their text content,
and returning structured data with metadata (page numbers, filename, type).
"""

import os
from typing import Any, Dict, List

# Try importing parsing packages; fallback to None if not installed so that we
# can raise a user-friendly error at runtime instead of a raw ImportError.
try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import docx
except ImportError:
    docx = None


class DocumentLoaderError(Exception):
    """Base exception class for document loading errors."""
    pass


class DocumentNotFoundError(DocumentLoaderError, FileNotFoundError):
    """Raised when the specified file path does not exist."""
    pass


class UnsupportedFormatError(DocumentLoaderError):
    """Raised when the file format is not supported by the loader."""
    pass


class CorruptedFileError(DocumentLoaderError):
    """Raised when the file is corrupted or cannot be read/decoded."""
    pass


def load_document(file_path: str) -> List[Dict[str, Any]]:
    """
    Loads and extracts text from a document (PDF, DOCX, or TXT).
    
    Args:
        file_path: Absolute or relative path to the file.
        
    Returns:
        A list of dictionaries representing document sections or pages:
        [
            {
                "text": str,
                "page_number": int,
                "file_name": str,
                "file_type": str
            },
            ...
        ]
        
    Raises:
        DocumentNotFoundError: If the file does not exist.
        UnsupportedFormatError: If the file extension is not supported.
        CorruptedFileError: If parsing fails due to bad/corrupt file content.
        DocumentLoaderError: If dependencies are missing or unexpected errors occur.
    """
    # Verify the target file exists
    if not os.path.exists(file_path):
        raise DocumentNotFoundError(f"The file at '{file_path}' was not found.")
    
    file_name = os.path.basename(file_path)
    _, ext = os.path.splitext(file_name)
    # Standardize extension check to lowercase and strip dot
    file_type = ext.lower().lstrip(".")
    
    if not file_type:
        raise UnsupportedFormatError(
            f"File '{file_name}' has no extension and cannot be processed."
        )
        
    # Route parsing logic based on the file extension
    if file_type == "txt":
        return _load_txt(file_path, file_name)
    elif file_type == "pdf":
        return _load_pdf(file_path, file_name)
    elif file_type == "docx":
        return _load_docx(file_path, file_name)
    else:
        raise UnsupportedFormatError(
            f"Unsupported file format '.{file_type}'. Supported formats: PDF, DOCX, TXT."
        )


def _load_txt(file_path: str, file_name: str) -> List[Dict[str, Any]]:
    """Reads and parses a plain text file, handling standard encodings."""
    # Try different encodings to handle diverse text formatting
    encodings = ["utf-8", "latin-1", "utf-16"]
    content = ""
    
    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                content = f.read()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise CorruptedFileError(
            f"Failed to decode TXT file '{file_name}' using standard encodings ({', '.join(encodings)})."
        )
        
    # Plain text files have no native pagination; treat whole document as page 1
    return [{
        "text": content,
        "page_number": 1,
        "file_name": file_name,
        "file_type": "txt"
    }]


def _load_pdf(file_path: str, file_name: str) -> List[Dict[str, Any]]:
    """Parses a PDF file page-by-page using pdfplumber."""
    if pdfplumber is None:
        raise DocumentLoaderError(
            "pdfplumber is required to load PDF files. Install it using 'pip install pdfplumber'."
        )
        
    pages_data: List[Dict[str, Any]] = []
    try:
        with pdfplumber.open(file_path) as pdf:
            if not pdf.pages:
                raise CorruptedFileError(f"PDF file '{file_name}' contains no pages.")
                
            for idx, page in enumerate(pdf.pages, start=1):
                try:
                    text = page.extract_text()
                    # Skip empty pages or pages containing only whitespace
                    if text and text.strip():
                        pages_data.append({
                            "text": text.strip(),
                            "page_number": idx,
                            "file_name": file_name,
                            "file_type": "pdf"
                        })
                except Exception as page_err:
                    raise CorruptedFileError(
                        f"Error extracting text from page {idx} of PDF '{file_name}': {page_err}"
                    ) from page_err
    except Exception as e:
        if isinstance(e, CorruptedFileError):
            raise e
        raise CorruptedFileError(f"Failed to open or parse PDF '{file_name}': {e}") from e
        
    return pages_data


def _load_docx(file_path: str, file_name: str) -> List[Dict[str, Any]]:
    """Parses a DOCX file using python-docx, extracting paragraph and table text."""
    if docx is None:
        raise DocumentLoaderError(
            "python-docx is required to load DOCX files. Install it using 'pip install python-docx'."
        )
        
    try:
        doc = docx.Document(file_path)
        text_parts: List[str] = []
        
        # Extract paragraph text
        for para in doc.paragraphs:
            val = para.text.strip()
            if val:
                text_parts.append(val)
                
        # Extract table text cells (separated by pipe symbols for structural indexing)
        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                # Avoid duplicate cell outputs if cells are merged across columns
                unique_row_text: List[str] = []
                for txt in row_text:
                    if not unique_row_text or unique_row_text[-1] != txt:
                        unique_row_text.append(txt)
                if unique_row_text:
                    text_parts.append(" | ".join(unique_row_text))
                    
        full_text = "\n".join(text_parts)
        
        if not full_text.strip():
            raise CorruptedFileError(f"DOCX file '{file_name}' contains no readable text.")
            
    except Exception as e:
        if isinstance(e, CorruptedFileError):
            raise e
        raise CorruptedFileError(f"Failed to open or parse DOCX '{file_name}': {e}") from e
        
    # Word documents lack standard physical page offsets; treat as page 1
    return [{
        "text": full_text.strip(),
        "page_number": 1,
        "file_name": file_name,
        "file_type": "docx"
    }]
