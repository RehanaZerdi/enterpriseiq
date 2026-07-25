"""
Test script for verifying EnterpriseIQ end-to-end LangGraph RAG workflow.

Runs a series of tenant-specific policy questions through the compiled graph
to validate query classification, retrieval, grading, answering, and evaluation.
"""

import os
import sys

# Add project root to sys.path to enable imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from src.orchestration.graph import run_graph


def run_tests() -> None:
    """Runs the 3 target query tests and outputs formatted execution summaries."""
    test_cases = [
        {
            "question": "What is the notice period for Senior Engineer?",
            "tenant_id": "techcorp",
            "user_role": "employee"
        },
        {
            "question": "How many sick leaves do MediCare nurses get?",
            "tenant_id": "medicare",
            "user_role": "employee"
        },
        {
            "question": "What is the mandatory RBI leave for FinBank?",
            "tenant_id": "finbank",
            "user_role": "employee"
        }
    ]
    
    print("=" * 80)
    print("Running End-to-End LangGraph RAG Pipeline Verification")
    print("=" * 80)
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n[Test Case {i}]")
        print(f"  Tenant:    {case['tenant_id']}")
        print(f"  Question:  '{case['question']}'")
        print("-" * 80)
        
        try:
            res = run_graph(
                question=case["question"],
                tenant_id=case["tenant_id"],
                user_role=case["user_role"],
                chat_history=[]
            )
            print(f"  Answer:     {res['answer']}")
            print(f"  Sources:    {res['sources']}")
            print(f"  Confidence: {res['confidence']:.4f}")
            print(f"  Language:   {res['language']}")
            print("-" * 80)
        except Exception as e:
            print(f"  ERROR executing graph run: {e}")
            import traceback
            traceback.print_exc()
            
    print("\n" + "=" * 80)
    print("End-to-end verification completed.")


if __name__ == "__main__":
    run_tests()
