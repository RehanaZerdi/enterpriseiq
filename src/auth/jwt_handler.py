"""
JWT Handler module for EnterpriseIQ.

Provides utilities for generating, decoding, and validating JSON Web Tokens (JWT)
for user authentication and role-based access control (RBAC).
"""

import datetime
from typing import Dict, Any

# Import config settings for secret key lookup
from config.settings import settings

# Lazy import python-jose and fastapi to prevent startup import crashes
try:
    from jose import jwt, JWTError
except ImportError:
    jwt = None
    JWTError = None

try:
    from fastapi import HTTPException, status
except ImportError:
    HTTPException = None
    status = None


class JWTAuthError(Exception):
    """Base exception class for JWT authentication errors."""
    pass


def _check_dependencies() -> None:
    """Helper method to ensure authentication dependencies are installed."""
    if jwt is None:
        raise JWTAuthError(
            "python-jose is not installed. Please install it using 'pip install python-jose[cryptography]'."
        )
    if HTTPException is None:
        raise JWTAuthError(
            "fastapi is not installed. Please install it using 'pip install fastapi'."
        )


def create_token(user_id: str, tenant_id: str, role: str) -> str:
    """
    Generates a JWT access token containing user identity and tenant scope.
    
    Args:
        user_id: The unique identifier of the user.
        tenant_id: The tenant scope key.
        role: The role assignment of the user (e.g. employee, admin).
        
    Returns:
        The encoded JWT token string.
    """
    _check_dependencies()
    
    # Standardize token expiration window to 8 hours
    expire = datetime.datetime.utcnow() + datetime.timedelta(hours=8)
    
    # Formulate payload parameters
    payload = {
        "sub": user_id,
        "user_id": user_id,
        "tenant_id": tenant_id,
        "role": role,
        "exp": expire
    }
    
    try:
        # Encode token using HS256 algorithm
        token = jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm="HS256")
        return token
    except Exception as e:
        raise JWTAuthError(f"Failed to generate access token: {e}") from e


def verify_token(token: str) -> Dict[str, Any]:
    """
    Decodes and validates a JSON Web Token.
    
    Args:
        token: The encoded JWT string.
        
    Returns:
        The decoded payload dictionary.
        
    Raises:
        fastapi.HTTPException: 401 Unauthorized if the token is invalid or expired.
    """
    _check_dependencies()
    
    try:
        # Decode and verify token signature and expiration
        payload = jwt.decode(
            token, 
            settings.JWT_SECRET_KEY, 
            algorithms=["HS256"]
        )
        return payload
    except JWTError as e:
        # Standard HTTP 401 response for credentials validation failures
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials or token is expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from e


def get_current_user(token: str) -> Dict[str, str]:
    """
    Authenticates a token and extracts user identity credentials.
    
    Args:
        token: The active authentication token.
        
    Returns:
        A dictionary containing:
        {"user_id": str, "tenant_id": str, "role": str}
        
    Raises:
        fastapi.HTTPException: 401 Unauthorized if claims are missing.
    """
    _check_dependencies()
    
    # 1. Parse and validate the token signature
    payload = verify_token(token)
    
    # 2. Extract and check the mandatory identity claims
    user_id = payload.get("user_id") or payload.get("sub")
    tenant_id = payload.get("tenant_id")
    role = payload.get("role")
    
    if not user_id or not tenant_id or not role:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token contains invalid or incomplete claims.",
            headers={"WWW-Authenticate": "Bearer"},
        )
        
    return {
        "user_id": str(user_id),
        "tenant_id": str(tenant_id),
        "role": str(role)
    }
