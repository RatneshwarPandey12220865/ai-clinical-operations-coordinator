"""Application settings, loaded from environment variables or a .env file."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "AI Clinical Operations Coordinator"

    # Database: SQLite for local dev, PostgreSQL in production
    # e.g. postgresql+psycopg2://clinops:clinops@localhost:5432/clinops
    database_url: str = "sqlite:///./clinops.db"

    # Auth
    jwt_secret: str = "change-me-in-production-use-a-long-random-string"
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 60
    # Login brute-force protection: lock a username for the window after this many failures (0 disables)
    login_max_failures: int = 5
    login_window_seconds: int = 900

    # Field-level encryption key (Fernet, urlsafe base64 32 bytes).
    # Generate: python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
    # If empty, a key is derived from jwt_secret (dev only).
    field_encryption_key: str = ""

    # LLM provider: mock | anthropic | ollama | huggingface
    llm_provider: str = "mock"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-5"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    llm_max_retries: int = 2

    # Hugging Face models. Each degrades gracefully (with a logged warning) if the library or
    # model is unavailable: embeddings -> hashing, NER -> regex-only masking, NLI judge -> heuristic.
    hf_cache_dir: str = ""  # defaults to the huggingface_hub cache
    embedding_backend: str = "sentence-transformers"  # sentence-transformers | hashing
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    phi_ner_model: str = "obi/deid_roberta_i2b2"  # empty disables the NER de-identification pass
    phi_ner_threshold: float = 0.5
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    nli_entailment_threshold: float = 0.5

    # Hugging Face LLM provider (LLM_PROVIDER=huggingface): serverless Inference API / Inference
    # Endpoint, or a self-hosted Text Generation Inference server via HF_BASE_URL.
    hf_model: str = "Qwen/Qwen2.5-7B-Instruct"
    hf_token: str = ""
    hf_base_url: str = ""

    # RAG
    embedding_dim: int = 512  # hashing backend only
    chunk_size: int = 800
    chunk_overlap: int = 120
    rag_top_k: int = 4

    # Workflow
    task_execution: str = "background"  # background | sync
    allow_self_approval: bool = False
    bottleneck_window_days: int = 7

    seed_demo_data: bool = True
    auto_migrate: bool = True  # run `alembic upgrade head` on startup

    # Integrations
    fhir_base_url: str = ""  # e.g. https://hapi.fhir.org/baseR4
    fhir_bearer_token: str = ""
    fhir_mrn_system: str = ""  # identifier.system treated as MRN; empty = identifier with type code "MR"
    integration_default_department: str = "Cardiology"
    mllp_host: str = "127.0.0.1"
    mllp_port: int = 2575

    # Quality evaluation judge: nli (HF cross-encoder) | heuristic (lexical) | llm (uses LLM_PROVIDER)
    eval_mode: str = "nli"
    eval_on_generation: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
