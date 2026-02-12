"""
Application settings — loaded from environment variables.

Uses pydantic-settings for type-safe, validated configuration.
All settings have sensible defaults for local development.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Server
    port: int = 3001
    environment: str = "development"
    log_level: str = "INFO"

    # Ollama
    ollama_url: str = "http://localhost:11434"
    ollama_default_model: str = "llama3.2"
    ollama_large_model: str = "deepseek-r1:8b"
    ollama_timeout: int = 120  # seconds

    # Redis
    redis_url: str = "redis://localhost:6379"
    session_ttl: int = 3600  # 1 hour default session TTL

    # ChromaDB
    chromadb_path: str = "./data/chromadb"

    # Session
    max_session_messages: int = 50  # sliding window size
    max_sessions: int = 100  # max concurrent sessions

    # Auth
    api_key: str = ""  # Empty = auth disabled
    rate_limit_rpm: int = 10  # Unauthenticated requests per minute
    rate_limit_block_after: int = 3  # Auto-block after N violations

    # Retry
    ollama_max_retries: int = 3

    # CORS
    cors_origins: list[str] = ["*"]

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


# Singleton
settings = Settings()
