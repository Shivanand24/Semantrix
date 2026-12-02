"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Semantrix backend."""

    semantrix_env: str = "development"
    database_url: str = "sqlite:///./semantrix.db"
    qdrant_url: str = "http://localhost:6333"
    centroid_backend: str = "qdrant"  # "qdrant" | "memory"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    working_dataset_path: str = "../data/processed/working_10k.jsonl"
    embeddings_cache_path: str = "../data/processed/embeddings_minilm_10k.npz"

    # Hosted LLM settings (provider-swappable behind LLMAdjudicator)
    llm_provider: str = "mock"  # "openai" | "anthropic" | "gemini" | "mock"
    llm_model: str = ""
    llm_api_key: str = Field(default="", repr=False)
    llm_base_url: str = ""
    llm_timeout_sec: float = 15.0
    llm_max_retries: int = 2

    # Optional provider-specific fallback keys so switching LLM_PROVIDER needs only one env change
    openai_api_key: str = Field(default="", repr=False)
    anthropic_api_key: str = Field(default="", repr=False)
    gemini_api_key: str = Field(default="", repr=False)

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def resolved_llm_api_key(self, provider: str | None = None) -> str:
        """Return explicit LLM_API_KEY or matching provider-specific key without exposing it in repr."""
        if self.llm_api_key:
            return self.llm_api_key
        prov = (provider or self.llm_provider).lower().strip()
        if prov == "openai":
            return self.openai_api_key
        if prov == "anthropic":
            return self.anthropic_api_key
        if prov == "gemini":
            return self.gemini_api_key
        return ""


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
