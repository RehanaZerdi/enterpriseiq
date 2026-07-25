"""
FastAPI application entry point for EnterpriseIQ.

Sets up the application instance, registers CORS middleware, includes API endpoints
routing modules, and defines the basic health check endpoint.
"""

# Try importing FastAPI modules; fall back to None to raise clean errors if missing
try:
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
except ImportError:
    FastAPI = None
    CORSMiddleware = None


class APIError(Exception):
    """Base exception class for API configuration issues."""
    pass


if FastAPI is None or CORSMiddleware is None:
    raise APIError(
        "FastAPI or CORS middleware dependencies are missing. Install them via 'pip install fastapi uvicorn'."
    )

# 1. Instantiate FastAPI application
app = FastAPI(
    title="EnterpriseIQ API",
    description="Multi-tenant Enterprise Knowledge Assistant backend REST API",
    version="1.0.0"
)

# 2. Add CORS Middleware (allowing all origins for demo/testing setup)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 3. Health Check Endpoint
@app.get("/health", tags=["System"])
async def health_check() -> dict:
    """
    Health check endpoint to verify backend service status.
    
    Returns:
        A dictionary containing service health status and API version.
    """
    return {
        "status": "healthy",
        "version": "1.0.0"
    }


# 4. Include Routers
# Note: Routers are imported and included at the bottom to avoid potential circular imports
try:
    from api.routers.auth import router as auth_router
    from api.routers.chat import router as chat_router
    from api.routers.feedback import router as feedback_router
    
    app.include_router(auth_router, prefix="/auth", tags=["Authentication"])
    app.include_router(chat_router, prefix="/chat", tags=["Chat & RAG"])
    app.include_router(feedback_router, prefix="/feedback", tags=["Feedback"])
except ImportError as e:
    # Print a startup warning to let developer know routers are pending creation
    print(f"Warning: Failed to import/include some routers: {e}")
