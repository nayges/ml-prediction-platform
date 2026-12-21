from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "ML Prediction Platform"
    database_url: str = "postgresql+psycopg://mlpred:mlpred_local_dev@localhost:5433/mlpred"
    artifacts_dir: str = str(Path(__file__).resolve().parents[2] / "artifacts")
    cors_origins: str = "http://localhost:5202,http://127.0.0.1:5202,http://localhost:5173"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
