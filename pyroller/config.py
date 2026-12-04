"""Stable file-engine options. Algorithm experiments are not runtime options."""

from dataclasses import dataclass, field
import os
from pathlib import Path


@dataclass(frozen=True)
class EngineConfig:
    alignment_backend: str = field(
        default_factory=lambda: os.environ.get("PYROLLER_ALIGNMENT_BACKEND", "whisper")
    )
    llm_base_url: str | None = field(
        default_factory=lambda: os.environ.get("PYROLLER_LLM_BASE_URL")
    )
    llm_model: str | None = field(
        default_factory=lambda: os.environ.get("PYROLLER_LLM_MODEL")
    )
    llm_api_key_env: str = "PYROLLER_LLM_API_KEY"
    llm_api_key_file: Path | None = field(
        default_factory=lambda: os.environ.get("PYROLLER_LLM_API_KEY_FILE")
    )
    llm_timeout: float = 300.0
    language: str = "auto"
    alignment_mode: str = field(
        default_factory=lambda: os.environ.get("PYROLLER_ALIGNMENT_MODE", "ordered")
    )
    cache_dir: Path = Path.home() / ".cache/py-roller/v1"
    whisper_model: Path | None = None
    ctc_model: Path | None = None
    audio_mode: str = "mix"
    ctc_device: str = "auto"
    offline: bool = False
    cpu_threads: int = 4
    previews: bool = True

    def __post_init__(self):
        if self.alignment_backend not in ("whisper", "llm"):
            raise ValueError("alignment_backend must be whisper or llm")
        if self.llm_base_url is not None:
            from urllib.parse import urlsplit

            if not isinstance(self.llm_base_url, str):
                raise ValueError("llm_base_url must be a string")
            u = urlsplit(self.llm_base_url)
            if (
                u.scheme not in ("http", "https")
                or not u.hostname
                or u.username is not None
                or u.password is not None
                or u.query
                or u.fragment
                or any(ord(c) <= 32 or ord(c) == 127 for c in self.llm_base_url)
            ):
                raise ValueError(
                    "llm_base_url must be an HTTP(S) URL without credentials/query/fragment"
                )
            # urlsplit otherwise defers invalid/non-numeric port errors until IO.
            _ = u.port
        if self.llm_model is not None and (
            not isinstance(self.llm_model, str) or not self.llm_model.strip()
        ):
            raise ValueError("llm_model must be nonempty")
        if not isinstance(self.llm_api_key_env, str) or not self.llm_api_key_env:
            raise ValueError("llm_api_key_env must name an environment variable")
        import math

        if (
            type(self.llm_timeout) not in (int, float)
            or not math.isfinite(self.llm_timeout)
            or not 0 < self.llm_timeout <= 1800
        ):
            raise ValueError("llm_timeout must be between 0 and 1800 seconds")
        if self.language not in ("auto", "en", "zh", "zh-en", "mul"):
            raise ValueError("language must be auto, en, zh, zh-en or mul")
        if self.alignment_mode not in ("unordered", "ordered"):
            raise ValueError("alignment_mode must be unordered or ordered")
        if self.audio_mode not in ("mix", "vocals"):
            raise ValueError("audio_mode must be mix or vocals")
        if self.ctc_device not in ("auto", "cpu", "mps"):
            raise ValueError("ctc_device must be auto, cpu or mps")
        if type(self.cpu_threads) is not int or self.cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer")
        for key in ("offline", "previews"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        for key in ("cache_dir", "whisper_model", "ctc_model", "llm_api_key_file"):
            value = getattr(self, key)
            if value is not None:
                object.__setattr__(self, key, Path(value).expanduser().resolve())
