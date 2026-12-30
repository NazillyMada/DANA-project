"""Settings. Every value can be overridden with a LEGALRAG_* variable or a .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LEGALRAG_", env_file=".env", extra="ignore")

    ollama_url: str = "http://localhost:11434"
    vlm_model: str = "qwen3-vl:4b-instruct"
    embed_model: str = "qwen3-embedding:0.6b"
    request_timeout: float = 900.0
    num_ctx: int = 8192
    max_answer_tokens: int = 900

    log_level: str = "INFO"  # INFO includes the text of questions and answers

    data_dir: Path = ROOT / "data"
    storage_dir: Path = ROOT / "storage"
    # Set to use a Qdrant server; otherwise Qdrant runs embedded in storage_dir.
    qdrant_url: str | None = None

    render_dpi: int = 150
    low_confidence: float = 0.90

    top_k: int = 4
    max_images: int = 1  # each image costs about 45 s on a laptop CPU

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


settings = Settings()
