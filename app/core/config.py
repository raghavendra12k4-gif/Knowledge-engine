from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    db_filename: str = "engine.db"
    dev_origin: str = "http://localhost:5173"
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    embedding_device: str | None = None
    vector_collection: str = "chunks"

    # OCR (Stage A3)
    ocr_confidence_threshold: float = 0.60
    ocr_language: str = "eng"
    ocr_vision_enabled: bool = False
    ocr_vision_model: str = "gemini-2.5-flash"
    gemini_api_key: str | None = None

    # LLM (Stage A5)
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    ollama_host: str = "http://localhost:11434"
    llm_timeout_seconds: float = 60.0

    # A5.6 Abstention — teach the system when not to answer.
    #
    # Retrieval scores (RRF) are ranking scores, not calibrated probabilities, so
    # this gate is deliberately loose and tuned later (Stage C1).  The default
    # sits below the rank-one single-channel RRF floor (1/61 ~= 0.0164) so a
    # strong hit found by only one retrieval channel is not auto-abstained.
    abstention_enabled: bool = True
    abstention_min_sources: int = 1
    abstention_min_relevance: float = 0.015
    # Off-topic gate: a source must have enough vector similarity OR contain
    # most of the question's meaningful words.
    abstention_min_vector_similarity: float = 0.6
    abstention_min_keyword_coverage: float = 0.6
    # Fuzzy structured matches have no vector score or matched terms, so they
    # use a separate deterministic confidence threshold.
    abstention_min_structured_fuzzy_similarity: float = 0.6
    # When true, low-confidence / flagged OCR sources do not count as evidence.
    abstention_require_high_confidence: bool = True
    abstention_min_confidence: float = 0.5

    # A5.6 Conversation memory — keep the last N messages so follow-ups keep
    # context without consuming unlimited context.
    memory_max_messages: int = 10

    @property
    def originals_dir(self) -> Path:
        return self.data_dir / "originals"

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def pages_dir(self) -> Path:
        return self.data_dir / "pages"

    @property
    def comments_dir(self) -> Path:
        return self.data_dir / "comments"

    @property
    def notes_dir(self) -> Path:
        return self.data_dir / "notes"

    @property
    def ocr_cache_dir(self) -> Path:
        return self.data_dir / "ocr_cache"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_filename


settings = Settings()
