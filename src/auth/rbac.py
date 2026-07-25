"""
Role-Based Access Control (RBAC) module for EnterpriseIQ.

Defines the UserRole enum, role-based permission sets, permission checking utilities,
and FastAPI dependencies to secure endpoints based on user roles and hierarchies.
"""

from enum import Enum
from typing import Any, Dict, List

# Try importing FastAPI modules; fall back to None to raise clean errors if missing
try:
    from fastapi import Depends, HTTPException, status
    from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
except ImportError:
    Depends = None
    HTTPException = None
    status = None
    HTTPBearer = None
    HTTPAuthorizationCredentials = None

# Import token handler
from src.auth.jwt_handler import get_current_user


class UserRole(str, Enum):
    """Enumeration of system roles within EnterpriseIQ."""
    ADMIN = "admin"
    HR_MANAGER = "hr_manager"
    EMPLOYEE = "employee"


# Map permission arrays to role strings
ROLE_PERMISSIONS: Dict[str, List[str]] = {
    UserRole.ADMIN.value: [
        "upload_documents",
        "view_analytics",
        "manage_tenants",
        "chat",
        "view_history"
    ],
    UserRole.HR_MANAGER.value: [
        "view_analytics",
        "chat",
        "view_history",
        "manage_documents"
    ],
    UserRole.EMPLOYEE.value: [
        "chat",
        "view_history",
        "give_feedback"
    ]
}

# Role hierarchy levels (higher values indicate greater access authorization)
ROLE_LEVELS: Dict[str, int] = {
    UserRole.EMPLOYEE.value: 1,
    UserRole.HR_MANAGER.value: 2,
    UserRole.ADMIN.value: 3
}


class RBACError(Exception):
    """Base exception class for RBAC validation issues."""
    pass


def check_permission(role: str, permission: str) -> bool:
    """
    Checks if a role possesses a specific permission name.
    
    Args:
        role: The role name string.
        permission: The permission label.
        
    Returns:
        True if the permission is mapped to the role, otherwise False.
    """
    permissions = ROLE_PERMISSIONS.get(role.lower().strip(), [])
    return permission in permissions


# Initialize security bearer scheme for FastAPI endpoints
security = HTTPBearer() if HTTPBearer is not None else None


def require_role(required_role: UserRole) -> Any:
    """
    FastAPI dependency factory that returns a dependency function to enforce role authorization.
    
    Verifies that the user authenticated by the JWT token has a role meeting or
    exceeding the required hierarchy level.
    
    Args:
        required_role: The minimum UserRole enum value required for access.
        
    Returns:
        A callable dependency function for FastAPI route checking.
        
    Raises:
        RBACError: If FastAPI dependencies are missing in the environment.
    """
    if Depends is None or HTTPException is None or status is None or security is None:
        raise RBACError(
            "FastAPI dependencies are missing. Install them via 'pip install fastapi'."
        )
        
    def dependency(
        credentials: HTTPAuthorizationCredentials = Depends(security)
    ) -> Dict[str, Any]:
        """Runs the validation logic against credentials header."""
        token = credentials.credentials
        user = get_current_user(token)
        
        user_role = user.get("role")
        if not user_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied. User role details are missing from credentials."
            )
            
        # Evaluate role permissions based on hierarchy level
        user_level = ROLE_LEVELS.get(user_role, 0)
        req_level = ROLE_LEVELS.get(required_role.value, 999)  # Fallback to high value if unknown
        
        if user_level < req_level:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Insufficient permissions. Required role: '{required_role.value}', "
                    f"user role: '{user_role}'."
                )
            )
            
        return user
        
    return dependency
