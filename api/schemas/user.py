from pydantic import BaseModel

class LoginRequest(BaseModel):
    email: str
    tenant_id: str
    role: str

class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    tenant_id: str
    role: str