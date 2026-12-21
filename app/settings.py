from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.paths import CONFIG_EXAMPLE, ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MAHD_", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8000
    data_dir: Path = Field(default=ROOT / "data")
    allow_external_network: bool = False
    external_api_key: str | None = Field(default=None, alias="MAHD_EXTERNAL_API_KEY")

    def db_path(self) -> Path:
        return self.data_dir / "mahd.sqlite"

    def projects_dir(self) -> Path:
        return self.data_dir / "projects"


def load_yaml_config(path: Path | None = None) -> dict[str, Any]:
    target = path or CONFIG_EXAMPLE
    if not target.exists():
        return {}
    with target.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.projects_dir().mkdir(parents=True, exist_ok=True)
    return settings
