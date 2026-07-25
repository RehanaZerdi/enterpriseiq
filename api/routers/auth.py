from fastapi import APIRouter
from api.schemas.user import LoginRequest, LoginResponse
from src.auth.jwt_handler import create_token
import uuid

router = APIRouter()

@router.post("/login", response_model=LoginResponse)
def login(request: LoginRequest):
    user_id = str(uuid.uuid4())
    token = create_token(user_id, request.tenant_id, request.role)
    return LoginResponse(
        access_token=token,
        user_id=user_id,
        tenant_id=request.tenant_id,
        role=request.role
    )