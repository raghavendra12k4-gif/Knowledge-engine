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
    def ocr_cache_dir(self) -> Path:
        return self.data_dir / "ocr_cache"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_filename


settings = Settings()
