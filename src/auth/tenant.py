"""
Tenant security module for EnterpriseIQ.

Enforces multi-tenant data isolation by validating tenant credentials and access scopes
at the request level.
"""

from typing import Any, Dict

# Try importing FastAPI modules; fall back to None to raise clean errors if missing
try:
    from fastapi import HTTPException, status
except ImportError:
    HTTPException = None
    status = None


class TenantSecurityError(Exception):
    """Base exception class for tenant security issues."""
    pass


def _check_dependencies() -> None:
    """Helper method to ensure FastAPI is installed."""
    if HTTPException is None or status is None:
        raise TenantSecurityError(
            "FastAPI dependencies are missing. Install them via 'pip install fastapi'."
        )


def get_tenant_id_from_token(token_payload: Dict[str, Any]) -> str:
    """
    Extracts the tenant identifier from the decoded JWT payload.
    
    Args:
        token_payload: Decoded payload dictionary from verify_token.
        
    Returns:
        The tenant_id string.
        
    Raises:
        fastapi.HTTPException: 400 Bad Request if tenant_id is missing.
    """
    _check_dependencies()
    
    tenant_id = token_payload.get("tenant_id")
    if not tenant_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Malformed token: tenant_id claim is missing."
        )
        
    return str(tenant_id)


def validate_tenant_access(user_tenant: str, requested_tenant: str) -> bool:
    """
    Verifies that the user's tenant scope matches the requested tenant data namespace.
    
    Enforces tenant isolation by preventing cross-tenant data requests.
    
    Args:
        user_tenant: The tenant ID associated with the user's JWT.
        requested_tenant: The tenant ID of the data partition being requested.
        
    Returns:
        True if the scopes match.
        
    Raises:
        fastapi.HTTPException: 403 Forbidden if there is a mismatch.
    """
    _check_dependencies()
    
    # Normalize inputs to verify exact match
    user_tenant_normalized = user_tenant.strip().lower()
    requested_tenant_normalized = requested_tenant.strip().lower()
    
    if user_tenant_normalized != requested_tenant_normalized:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: cannot access other tenant data"
        )
        
    return True
