"""
Test script for verifying EnterpriseIQ hybrid search retrieval.

Runs a series of queries against the 'techcorp' tenant collection to validate
dense search, sparse search, RRF combination, and CrossEncoder reranking.
"""

import os
import sys

# Add project root to sys.path to enable imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from src.retrieval.hybrid_retriever import hybrid_search


def run_tests() -> None:
    """Runs verification queries against techcorp tenant and prints retrieval metrics."""
    queries = [
        "What is the notice period for Senior Engineer?",
        "How many sick leaves do employees get?",
        "What is the IT security password policy?",
        "How do I escalate a complaint?",
        "What is the remote work policy?"
    ]
    
    tenant_id = "techcorp"
    
    print("=" * 80)
    print(f"Running Hybrid Search Retrieval Verification for Tenant: {tenant_id}")
    print("=" * 80)
    
    for i, query in enumerate(queries, 1):
        print(f"\n[Query {i}] '{query}'")
        print("-" * 80)
        
        try:
            # Retrieve top 5 final reranked chunks
            results = hybrid_search(query, tenant_id, top_k=5)
            
            if not results:
                print(" -> No results returned for this query. Check if collections have records.")
                continue
                
            # Print the top 3 results for visual clarity
            for rank, res in enumerate(results[:3], 1):
                # Format text segment snippet
                text_snippet = res["text"].replace("\n", " ")
                if len(text_snippet) > 130:
                    text_snippet = text_snippet[:127] + "..."
                    
                print(f"Rank {rank}:")
                print(f"  Source Document: {os.path.basename(res['source'])} (Page {res['page_number']})")
                print(f"  Text Snippet:    {text_snippet}")
                print(f"  RRF Score:       {res.get('rrf_score', 0.0):.6f}")
                print(f"  Rerank Score:    {res.get('rerank_score', 0.0):.6f}")
                print()
                
        except Exception as e:
            print(f"ERROR executing search for query '{query}': {e}")
            import traceback
            traceback.print_exc()
            
    print("\n" + "=" * 80)
    print("Retrieval verification completed.")


if __name__ == "__main__":
    run_tests()
