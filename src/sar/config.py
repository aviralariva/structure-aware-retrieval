"""Runtime settings, read from environment / .env (see .env.example)."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Generator (OpenAI-compatible: vLLM, LM Studio, Ollama, mlx_lm.server)
    llm_base_url: str = "http://localhost:8001/v1"
    llm_api_key: str = "none"
    llm_served_name: str = "generator"
    llm_max_model_len: int = 32768

    # OpenRouter (scripts/run_eval_v2.py --backend openrouter); used only by that backend, never logged
    openrouter_api_key: str = ""

    # Embeddings
    embed_base_url: str = "http://localhost:8002/v1"
    embed_served_name: str = "embedder"
    embed_dim: int = 1024

    # Storage
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "chunks"
    doc_store_path: str = "data/store/docs.sqlite"
    image_store_dir: str = "data/store/images"
    asset_root: str = "data/mineru"        # figure/table images: <asset_root>/<doc_id>/<image_path> (set by the parser)

    # MinerU (empty URL = run the local mineru-kit CLI)
    mineru_url: str = ""
    mineru_tier: str = "standard"

    # Chunking and context budgets (tokens)
    chunk_target_tokens: int = 512
    chunk_max_tokens: int = 1024
    chunk_min_tokens: int = 64
    summary_budget_tokens: int = 12000


settings = Settings()
