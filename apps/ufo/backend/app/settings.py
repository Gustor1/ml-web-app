from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class UFOSettings(BaseSettings):
    app_name: str = "UFO Explorer API"
    default_backend_url: str = "http://localhost:8001"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache(maxsize=1)
def get_settings() -> UFOSettings:
    return UFOSettings()
