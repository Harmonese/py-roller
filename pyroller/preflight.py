"""Cheap job checks before separation, downloads or neural inference."""

import importlib
import shutil

from .backends.catalog import checkpoint_available
from .errors import InvalidInput, MissingDependency, MissingResource


def check_explicit_models(config):
    kinds = ("ctc", "whisper") if config.alignment_backend == "whisper" else ("ctc",)
    for kind in kinds:
        path = getattr(config, kind + "_model")
        if path is not None and not checkpoint_available(path, kind):
            raise InvalidInput(
                f"Incomplete {kind} checkpoint: {path}",
                kind="incomplete_model",
                hint="Choose a complete local checkpoint, or unset this explicit model path and download a managed model.",
            )


def check_runtime_dependencies(config):
    if shutil.which("ffmpeg") is None:
        raise MissingResource(
            "FFmpeg is required; install it before running alignment",
            kind="ffmpeg_missing",
            hint="Install FFmpeg (on macOS: brew install ffmpeg), then run py-roller doctor.",
        )
    modules = ["torch", "transformers", "pyroller.hybrid._alignment"]
    if config.alignment_backend == "whisper":
        modules.append("faster_whisper")
    if config.audio_mode == "vocals":
        modules.extend(("demucs", "torchaudio"))
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:
            raise MissingDependency(
                f"Runtime dependency {name} is unavailable: {exc}",
                kind="dependency_missing",
                hint="Run py-roller doctor for details. Vocals needs py-roller[vocals]; multilingual phonemes need py-roller[mul] and espeak-ng.",
            ) from exc
    if config.language == "mul":
        from .backends.phonemes import dependencies

        dependencies()
