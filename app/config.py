import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    model_name: str = os.getenv("MODEL_NAME", "gpt-4o-mini")
    top_k: int = int(os.getenv("TOP_K", "4"))
    max_chars_per_chunk: int = int(os.getenv("MAX_CHARS_PER_CHUNK", "700"))


SETTINGS = Settings()
