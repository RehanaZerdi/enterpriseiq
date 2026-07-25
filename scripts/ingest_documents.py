"""
Document ingestion script for EnterpriseIQ.

Automates the ingestion of all documents found in the tenant directories
(techcorp, medicare, finbank) under data/raw.
If the directories are empty, it creates dummy files with test PII to demonstrate pipeline capabilities.
"""

import os
import sys
from typing import Dict, List

# Add the project root to the python path to resolve imports correctly
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from src.ingestion.pipeline import ingest_document

# List of demo tenants
TENANT_IDS = ["techcorp", "medicare", "finbank"]
DATA_DIR = os.path.join(project_root, "data", "raw")

# Fallback documents in case directories are empty
FALLBACK_DOCS = {
    "techcorp": {
        "hr_policy.txt": "HR Policy for TechCorp Solutions. All employees must refer to Alice Smith (HR Manager) at alice.smith@techcorp.com or +91 98765 43210 for leave queries. Headquarters are in Bengaluru.",
        "it_security.txt": "IT Security SOP. Sensitive access credentials must not be shared. Never store your Indian PAN Card number (e.g. BPTPA1234F) or Aadhaar number (e.g. 5432 1098 7654) on shared drives.",
        "code_of_conduct.txt": "Code of Conduct. TechCorp maintains a professional environment. CEO Bob Jones mandates ethical operations in our offices located in Mumbai."
    },
    "medicare": {
        "name": "MediCare Hospitals Pvt. Ltd.",
        "docs": {
            "hr_policy.txt": "HR Policy for MediCare. Nurse coordinator Sarah Connor (sarah.c@medicare.com, Phone: +91 87654 32109) handles shift allocations. Office is in New Delhi.",
            "it_security.txt": "IT Security SOP for Hospital Systems. Patient records are highly confidential. Do not print patient Aadhaar cards (e.g. 9876 5432 1098) or details at reception desk.",
            "code_of_conduct.txt": "Code of Conduct for Clinical Staff. Admin director Dr. David Vance oversees medical ethics across all clinics in Chennai."
        }
    },
    "finbank": {
        "name": "FinBank Capital Pvt. Ltd.",
        "docs": {
            "hr_policy.txt": "HR Policy for FinBank. Contact HR Associate Raj Patel (raj.patel@finbank.com, Phone: 9812345678) for retirement planning documents. Head office in Hyderabad.",
            "it_security.txt": "IT Security SOP. Financial compliance requires strict audit logging. Employees must provide scanned PAN cards (e.g. FGHIJ5678K) securely to compliance officer.",
            "code_of_conduct.txt": "Code of Conduct. Financial advisors must report conflict of interests immediately to Chief Compliance Officer Vikram Rao in Pune."
        }
    }
}


def provision_fallback_if_empty() -> None:
    """Checks each tenant folder and provisions fallback txt documents if empty."""
    for tenant_id in TENANT_IDS:
        tenant_dir = os.path.join(DATA_DIR, tenant_id)
        os.makedirs(tenant_dir, exist_ok=True)
        
        # Check if directory has files
        files = [f for f in os.listdir(tenant_dir) if os.path.isfile(os.path.join(tenant_dir, f))]
        
        if not files:
            print(f"No documents found in '{tenant_dir}'. Creating fallback files...")
            fallback_source = FALLBACK_DOCS.get(tenant_id, {})
            # If the dict contains subkey "docs" (like medicare/finbank structures above)
            docs_to_create = fallback_source.get("docs", fallback_source) if isinstance(fallback_source, dict) else {}
            
            for doc_name, doc_content in docs_to_create.items():
                if not doc_name.endswith(".txt"):
                    continue
                file_path = os.path.join(tenant_dir, doc_name)
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(doc_content)
                print(f" -> Created fallback: {doc_name}")


def run_ingestion() -> None:
    """Scans and ingests all documents present in the tenant directories."""
    # Ensure raw directory exists
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Provision mock files only if folders are empty
    provision_fallback_if_empty()
    
    print("\nStarting ingestion pipeline for EnterpriseIQ...\n" + "=" * 80)
    summaries: List[Dict] = []
    failed_ingestions = 0
    
    for tenant_id in TENANT_IDS:
        tenant_dir = os.path.join(DATA_DIR, tenant_id)
        
        # List all supported files in this directory (PDF, DOCX, TXT)
        supported_extensions = {".pdf", ".docx", ".txt"}
        files = [
            f for f in os.listdir(tenant_dir)
            if os.path.isfile(os.path.join(tenant_dir, f)) and os.path.splitext(f)[1].lower() in supported_extensions
        ]
        
        print(f"\nProcessing Tenant: {tenant_id}")
        print("-" * 50)
        
        if not files:
            print(f"No supported documents found for tenant '{tenant_id}'.")
            continue
            
        for file_name in sorted(files):
            file_path = os.path.join(tenant_dir, file_name)
            print(f"Ingesting: {file_name}...")
            
            try:
                # Call pipeline to ingest single document
                summary = ingest_document(
                    file_path=file_path,
                    tenant_id=tenant_id,
                    version="1.0.0"
                )
                summaries.append(summary)
                print(
                    f" -> SUCCESS: Chunks Stored: {summary['chunks_stored']} | "
                    f"PII Redacted: {summary['pii_redacted_count']}"
                )
            except Exception as e:
                failed_ingestions += 1
                print(f" -> FAILED to ingest {file_name}: {e}")
                
    print("\n" + "=" * 80 + "\nINGESTION PIPELINE RUN COMPLETE")
    print(f"Successfully processed: {len(summaries)} documents")
    print(f"Failed documents: {failed_ingestions}")
    print("=" * 80)
    
    # Print table summary
    if summaries:
        print(f"{'Tenant':<12} | {'Document':<40} | {'Chunks':<6} | {'PII Redacted':<12} | {'Status':<10}")
        print("-" * 90)
        for s in summaries:
            print(
                f"{s['tenant_id']:<12} | {s['file_name']:<40} | "
                f"{s['chunks_stored']:<6} | {s['pii_redacted_count']:<12} | {s['status']:<10}"
            )


if __name__ == "__main__":
    try:
        run_ingestion()
    except Exception as exc:
        print(f"Fatal error running ingestion: {exc}", file=sys.stderr)
        sys.exit(1)
