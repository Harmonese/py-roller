"""Read-only installation checks; never downloads or loads model weights."""

import importlib
import shutil
import sys

from . import __version__
from .backends.catalog import (
    MODELS,
    local_model,
    checkpoint_available,
    model_directory,
    legacy_model,
    model_kind,
    required_models,
)
from .config import EngineConfig


def model_inventory(config):
    models = []
    for kind, (repo, revision, _) in MODELS.items():
        if kind == model_kind("ctc", config) and kind != "ctc":
            continue
        repo, revision, _ = MODELS[model_kind(kind, config)]
        path = local_model(kind, config)
        complete = bool(path and checkpoint_available(path, kind))
        models.append(
            dict(
                kind=kind,
                actual_kind=model_kind(kind, config),
                required=kind in required_models(config),
                repo=repo,
                revision=revision,
                path=str(path) if path else None,
                available=complete,
                managed_path=str(model_directory(kind, config)),
                legacy_path=str(legacy)
                if (legacy := legacy_model(kind, config))
                else None,
            )
        )
    return models


def inspect(config=None):
    config = config or EngineConfig()
    checks = [
        dict(
            name="python",
            ok=(3, 10) <= sys.version_info[:2] < (3, 13),
            detail=sys.version.split()[0],
        ),
        dict(
            name="ffmpeg",
            ok=shutil.which("ffmpeg") is not None,
            detail=shutil.which("ffmpeg"),
        ),
    ]
    modules = [
        ("numpy", "numpy"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("cmudict", "cmudict"),
        ("native_ctc", "pyroller.hybrid._alignment"),
        ("opencc", "opencc"),
        ("pypinyin", "pypinyin"),
    ]
    if config.audio_mode == "vocals":
        modules += [("demucs", "demucs"), ("torchaudio", "torchaudio")]
    if config.alignment_backend == "whisper":
        modules += [("faster-whisper", "faster_whisper")]
    if config.language == "mul":
        modules += [("phonemizer", "phonemizer"), ("langid", "langid")]
    for name, module in modules:
        try:
            loaded = importlib.import_module(module)
            checks.append(
                dict(
                    name=name,
                    ok=True,
                    detail=getattr(loaded, "__version__", "importable"),
                )
            )
        except Exception as exc:
            checks.append(dict(name=name, ok=False, detail=str(exc)))
    models = model_inventory(config)
    if config.language == "mul":
        try:
            from .backends.phonemes import dependencies

            backend, _, _ = dependencies()
            checks.append(
                dict(name="espeak-ng", ok=True, detail=str(backend.version()))
            )
        except Exception as exc:
            checks.append(dict(name="espeak-ng", ok=False, detail=str(exc)))
    runtime_ok = all(check["ok"] for check in checks)
    try:
        import ssl

        network = dict(https_available=True, detail=ssl.OPENSSL_VERSION)
    except ImportError as exc:
        network = dict(https_available=False, detail=str(exc))
    if config.alignment_backend == "llm":
        checks.append(
            dict(
                name="llm.configuration",
                ok=bool(config.llm_base_url and config.llm_model),
                detail="Base URL and model configured"
                if config.llm_base_url and config.llm_model
                else "Set llm_base_url and llm_model",
            )
        )
        if not config.offline:
            from .backends.llm import key_for

            try:
                key_for(config)
                checks.append(
                    dict(name="llm.credentials", ok=True, detail="configured")
                )
            except Exception:
                checks.append(
                    dict(
                        name="llm.credentials",
                        ok=False,
                        detail="API key missing or unreadable",
                    )
                )
            checks.append(
                dict(
                    name="llm.https",
                    ok=network["https_available"],
                    detail=network["detail"],
                )
            )
        runtime_ok = all(check["ok"] for check in checks)
    return dict(
        protocol_version=2,
        engine="py-roller",
        engine_version=__version__,
        type="doctor",
        ready=runtime_ok
        and all(
            m["available"]
            for m in models
            if m["required"]
        ),
        runtime_ok=runtime_ok,
        checks=checks,
        models=models,
        network=network,
        capabilities=dict(
            languages=["en", "zh", "zh-en", "mul"],
            language_quality=dict(
                en="evaluated",
                zh="experimental",
                mul="experimental",
                **{"zh-en": "awaiting_real_song_validation"},
            ),
            formats=["lrc"],
            audio_modes=["mix", "vocals"],
            alignment_modes=["unordered", "ordered"],
            alignment_backends=["whisper", "llm"],
            llm_previews=False,
            revisable_previews=True,
            protocol_versions=[2],
        ),
    )
