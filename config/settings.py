"""
Configuration module for the EnterpriseIQ application.

This module defines the Settings class which loads and validates configuration
variables from the environment and a .env file.
"""

import os
from typing import Any, Dict
from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load environment variables from a .env file if present.
# This ensures os.environ is populated before Settings is instantiated.
load_dotenv()


class ConfigurationError(ValueError):
    """Raised when application configuration is invalid or missing."""
    pass


class Settings(BaseSettings):
    """
    Application settings for EnterpriseIQ.
    
    Loads configuration from environment variables or a .env file.
    Provides validation and default handling for essential connections.
    """
    # LLM Settings
    GROQ_API_KEY: str = Field(
        ..., 
        description="API key for Groq LLM inference service (llama-3.1-8b-instant)"
    )
    
    # Embeddings Settings
    COHERE_API_KEY: str = Field(
        ..., 
        description="API key for Cohere embedding service (embed-english-v3.0)"
    )
    
    # Vector DB Settings
    QDRANT_URL: str = Field(
        ..., 
        description="URL for the Qdrant Cloud or local instance"
    )
    QDRANT_API_KEY: str = Field(
        ..., 
        description="API key for the Qdrant instance"
    )
    
    # Observability Settings
    LANGFUSE_PUBLIC_KEY: str = Field(
        ..., 
        description="Public key for Langfuse observability platform"
    )
    LANGFUSE_SECRET_KEY: str = Field(
        ..., 
        description="Secret key for Langfuse observability platform"
    )
    
    # Auth Settings
    JWT_SECRET_KEY: str = Field(
        "placeholder_jwt_secret_key_for_development", 
        description="Secret key for signing JWT tokens"
    )
    
    # Relational Database Settings
    DATABASE_URL: str = Field(
        ..., 
        description="PostgreSQL connection string for SQLAlchemy"
    )

    # Configure Pydantic to read from .env file and ignore extra variables
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @field_validator("QDRANT_URL")
    @classmethod
    def validate_qdrant_url(cls, v: str) -> str:
        """
        Validates that the Qdrant URL is a valid web address or local address.
        """
        if not v:
            raise ValueError("QDRANT_URL cannot be empty")
        
        stripped = v.strip()
        if not (
            stripped.startswith("http://") or 
            stripped.startswith("https://") or 
            stripped.startswith("localhost") or 
            stripped.startswith("127.0.0.1")
        ):
            raise ValueError(
                f"QDRANT_URL must be a valid URL starting with http://, https://, or a local address. Got: {v}"
            )
        return stripped

    @field_validator("DATABASE_URL")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        """
        Validates the database URL and fixes common mismatches like postgres://.
        """
        if not v:
            raise ValueError("DATABASE_URL cannot be empty")
            
        stripped = v.strip()
        # Allow placeholder for development when database is not yet in use
        if "placeholder" in stripped.lower():
            return stripped

        # SQLAlchemy 2.0+ requires 'postgresql://' instead of 'postgres://'
        if stripped.startswith("postgres://"):
            # Auto-correct postgres:// to postgresql:// for compatibility with SQLAlchemy
            corrected = stripped.replace("postgres://", "postgresql://", 1)
            return corrected
        
        if not (stripped.startswith("postgresql://") or stripped.startswith("postgresql+")):
            raise ValueError(
                f"DATABASE_URL must be a PostgreSQL connection string (postgresql://...). Got: {v}"
            )
        return stripped


# Expose settings instance at the module level with detailed validation error catching
try:
    settings = Settings()
except Exception as e:
    from pydantic import ValidationError
    if isinstance(e, ValidationError):
        error_details = "\n".join([f"  - {err['loc'][0]}: {err['msg']}" for err in e.errors()])
        raise ConfigurationError(
            f"Configuration validation failed. Please check your environment variables or .env file.\nDetails:\n{error_details}"
        ) from e
    raise ConfigurationError(f"Failed to load settings: {e}") from e
