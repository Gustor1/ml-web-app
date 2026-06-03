from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class MNISTSettings(BaseSettings):
    app_name: str = "MNIST Digit Predictor"
    model_path: Path = Path("models/mnist_digits.joblib")
    default_backend_url: str = "http://localhost:8000"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache(maxsize=1)
def get_settings() -> MNISTSettings:
    return MNISTSettings()
