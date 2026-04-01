"""Centralised settings via pydantic-settings. All secrets from env vars."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", case_sensitive=False)
    gemini_api_key: str = ""
    primary_model: str = "gemini/gemini-2.5-flash"
    fallback_model: str = "gemini/gemini-1.5-flash"
    embedding_model: str = "models/gemini-embedding-001"
    chroma_persist_dir: str = "./data/chromadb"
    chroma_collection_name: str = "support_resolutions"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    eval_threshold: float = 0.70
    langsmith_api_key: str = ""
    langsmith_project: str = "masis-evals"
    log_level: str = "INFO"
    enable_tracing: bool = True
    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = Path(__file__).resolve().parent.parent / "data"

@lru_cache
def get_settings() -> Settings:
    return Settings()
