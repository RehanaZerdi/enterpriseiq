"""
API verification test script for EnterpriseIQ.

Tests /health, /auth/login, and /chat/query endpoints sequentially against
a running local FastAPI backend instance.
"""

import time
import requests

BASE_URL = "http://127.0.0.1:8000"


def run_api_tests() -> None:
    """Executes requests testing the 3 endpoints and prints responses."""
    print("Waiting 1 seconds for server to initialize...")
    time.sleep(1)
    
    print("\n" + "=" * 80)
    print("TEST 1: Health Check Endpoint")
    print("=" * 80)
    try:
        res = requests.get(f"{BASE_URL}/health")
        print(f"Status Code: {res.status_code}")
        print(f"Response:    {res.json()}")
    except Exception as e:
        print(f"Connection failed: {e}")
        return

    print("\n" + "=" * 80)
    print("TEST 2: Login Endpoint")
    print("=" * 80)
    login_payload = {
        "email": "test@techcorp.com",
        "tenant_id": "techcorp",
        "role": "employee"
    }
    try:
        res = requests.post(f"{BASE_URL}/auth/login", json=login_payload)
        print(f"Status Code: {res.status_code}")
        login_data = res.json()
        print(f"Response:    {login_data}")
        token = login_data.get("access_token")
    except Exception as e:
        print(f"Login failed: {e}")
        return

    if not token:
        print("Error: No access token returned. Aborting subsequent tests.")
        return

    print("\n" + "=" * 80)
    print("TEST 3: Chat Query Endpoint")
    print("=" * 80)
    query_payload = {
        "question": "What is the notice period?",
        "tenant_id": "techcorp",
        "session_id": "session-001"
    }
    headers = {
        "Authorization": f"Bearer {token}"
    }
    try:
        res = requests.post(f"{BASE_URL}/chat/query", json=query_payload, headers=headers)
        print(f"Status Code: {res.status_code}")
        print(f"Response:    {res.json()}")
    except Exception as e:
        print(f"Query failed: {e}")
        return
        
    print("\n" + "=" * 80)
    print("API verification completed.")


if __name__ == "__main__":
    run_api_tests()
