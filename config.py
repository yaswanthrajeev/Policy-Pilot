"""Configuration settings for the RAG chatbot backend."""

from functools import lru_cache
from pydantic_settings import BaseSettings
from typing import List, Optional
import os


class Settings(BaseSettings):
    """Application settings using Pydantic Settings for environment config."""
    
    # Groq LLM settings
    groq_api_key: str
    model_name: str = "llama3-8b-8192"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k_results: int = 8
    persist_directory: str = "db/"
    
    # Authentication settings
    secret_key: str = "your-secret-key-change-in-production-32chars"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 1440  # 24 hours
    
    # Database settings
    database_url: str = "sqlite:///./policypilot.db"
    
    # Conversation memory settings
    max_history_items: int = 5
    
    # Web scraper / crawler settings
    scraper_urls: List[str] = [
        "https://niti.gov.in/",
        "https://agriwelfare.gov.in/",
        "https://www.myscheme.gov.in/",
    ]
    scraper_interval_hours: int = 24
    scraper_request_timeout: int = 30
    scraper_user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36 PolicyPilotBot/1.0"
    )
    # Crawler-specific settings
    crawler_max_depth: int = 5
    crawler_max_pages_per_domain: int = 800
    crawler_request_delay: float = 1.5
    crawler_max_retries: int = 3
    crawler_respect_robots: bool = True
    crawler_allowed_domains: List[str] = [
        "india.gov.in",
        "niti.gov.in",
        "agriwelfare.gov.in",
        "rural.nic.in",
        "myscheme.gov.in",
    ]
    crawler_path_preferences: List[str] = [
        "/policies/", "/schemes/", "/documents/",
        "/publications/", "/programs/", "/initiatives/",
        "/scheme", "/yojana", "/search/", "/find-scheme",
        "/benefits/", "/eligibility/", "/apply/",
    ]
    crawler_state_file: str = "crawl_state.json"
    crawler_pdf_temp_dir: str = "tmp/policy_pdfs"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
