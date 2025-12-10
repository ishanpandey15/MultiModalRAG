"""Configuration module for the RAG system."""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class Config:
    """Configuration settings for the RAG system."""
    
    # Directory paths
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).parent.resolve())
    
    @property
    def PDF_FOLDER(self) -> Path:
        return self.BASE_DIR / "pdfs"
    
    @property
    def IMAGE_FOLDER(self) -> Path:
        return self.BASE_DIR / "extracted_images"
    
    @property
    def VECTOR_DB_DIR(self) -> Path:
        return self.BASE_DIR / "vector_db"
    
    # API Keys (from .env)
    GROQ_API_KEY: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "")
    )
    
    # Model settings
    EMBEDDING_MODEL: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", 
            "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    GROQ_MODEL: str = field(
        default_factory=lambda: os.getenv(
            "GROQ_MODEL", 
            "llama-3.3-70b-versatile"
        )
    )
    
    # Database settings
    DB_NAME: str = "pdf_image_rag_index"
    
    # RAG settings
    TOP_K_RESULTS: int = field(
        default_factory=lambda: int(os.getenv("TOP_K_RESULTS", "3"))
    )
    LLM_TEMPERATURE: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.1"))
    )
    
    # Formula settings
    ENABLE_FORMULA_EXTRACTION: bool = True
    MIN_IMAGE_SIZE: int = 30
    
    def __post_init__(self):
        """Create necessary directories after initialization."""
        self.PDF_FOLDER.mkdir(exist_ok=True)
        self.IMAGE_FOLDER.mkdir(exist_ok=True)
        self.VECTOR_DB_DIR.mkdir(exist_ok=True)
    
    def validate(self) -> tuple[bool, str]:
        """Validate configuration settings."""
        if not self.GROQ_API_KEY:
            return False, "GROQ_API_KEY not found in .env file"
        if not self.GROQ_API_KEY.startswith("gsk_"):
            return False, "Invalid GROQ_API_KEY format"
        return True, "Configuration valid"
    
    @property
    def db_path(self) -> Path:
        """Get the full database path."""
        return self.VECTOR_DB_DIR / self.DB_NAME


# Global config instance
config = Config()