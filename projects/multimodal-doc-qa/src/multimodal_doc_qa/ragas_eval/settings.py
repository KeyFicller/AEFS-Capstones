"""Judge settings, kept out of the pipeline's ``Settings``.

Nothing in ingest / ask / eval reads these values, so they live under their own environment
prefix (``MDQ_RAGAS_``) instead of ``MDQ_``: a judge tunable must not look like a knob of the
retrieval pipeline.
"""

import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class RagasSettings(BaseSettings):
    """Settings for the RAGAS judge, prefix ``MDQ_RAGAS_``."""

    model_config = SettingsConfigDict(env_prefix="MDQ_RAGAS_", extra="ignore")

    judge_model: str = "deepseek-flash"
    judge_base_url: str = "https://api.deepseek.com/v1"
    api_key_env: str = "DEEPSEEK_API_KEY"

    def api_key(self) -> str:
        """The judge API key, or an error naming the variable to set."""
        value = os.environ.get(self.api_key_env)
        if not value:
            raise RuntimeError(f"{self.api_key_env} is not set; the RAGAS judge cannot run")
        return value
