"""Persistent preferences for human commands, never implicit engine configuration."""

from dataclasses import MISSING, asdict, fields
import json
import os
from pathlib import Path
import tempfile

from .config import EngineConfig
from .errors import InvalidInput

ENVIRONMENT = {
    "alignment_backend": "PYROLLER_ALIGNMENT_BACKEND",
    "alignment_mode": "PYROLLER_ALIGNMENT_MODE",
    "llm_base_url": "PYROLLER_LLM_BASE_URL",
    "llm_model": "PYROLLER_LLM_MODEL",
    "llm_api_key_file": "PYROLLER_LLM_API_KEY_FILE",
    "cache_dir": "PYROLLER_CACHE_DIR",
}
FACTORY_DEFAULTS = {
    "alignment_backend": "whisper",
    "alignment_mode": "ordered",
    "llm_base_url": None,
    "llm_model": None,
    "llm_api_key_file": None,
}
PATH_KEYS = {"cache_dir", "whisper_model", "ctc_model", "llm_api_key_file"}
NULLABLE = {
    "whisper_model",
    "ctc_model",
    "llm_base_url",
    "llm_model",
    "llm_api_key_file",
}
BOOL_KEYS = {"offline", "previews"}
OPTION_KEYS = frozenset(f.name for f in fields(EngineConfig))


def defaults():
    return {
        f.name: f.default if f.default is not MISSING else FACTORY_DEFAULTS[f.name]
        for f in fields(EngineConfig)
    }


def config_path(explicit=None):
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return (root.expanduser() / "py-roller/config.json").resolve()


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def validate_options(options, *, base):
    if not isinstance(options, dict):
        raise ValueError("Configuration must be a JSON object")
    unknown = set(options) - OPTION_KEYS
    if unknown:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(unknown)))
    result = dict(options)
    for key, value in result.items():
        if value is None and key in NULLABLE:
            continue
        if key in BOOL_KEYS:
            valid = type(value) is bool
        elif key == "cpu_threads":
            valid = type(value) is int
        elif key == "llm_timeout":
            valid = type(value) in (int, float)
        else:
            valid = (
                isinstance(value, (str, Path))
                if key in PATH_KEYS
                else isinstance(value, str)
            )
            valid = valid and bool(str(value).strip())
        if not valid:
            raise ValueError(f"Invalid value type for {key}")
        if key in PATH_KEYS:
            path = Path(value).expanduser()
            result[key] = (
                (base / path).resolve() if not path.is_absolute() else path.resolve()
            )
    EngineConfig(**(defaults() | result))
    return result


def read_preferences(path, *, required=False):
    try:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            if not required:
                return {}
            raise InvalidInput(
                f"Configuration file does not exist: {path}",
                kind="configuration",
                hint="Choose an existing --config file, or use --no-config.",
            ) from None
        data = json.loads(text, object_pairs_hook=_pairs)
        return validate_options(data, base=path.parent)
    except InvalidInput:
        raise
    except (ValueError, TypeError) as exc:
        raise InvalidInput(
            f"Invalid configuration file {path}: {exc}",
            kind="configuration",
            hint="Fix this file, or use --no-config to bypass saved preferences.",
        ) from None


def resolve_options(args):
    values = defaults()
    sources = dict.fromkeys(values, "default")
    if not getattr(args, "no_config", False):
        path = config_path(getattr(args, "config", None))
        saved = read_preferences(
            path, required=getattr(args, "config", None) is not None
        )
        values.update(saved)
        sources.update(dict.fromkeys(saved, str(path)))
    for key, name in ENVIRONMENT.items():
        if name in os.environ:
            values[key] = os.environ[name]
            sources[key] = name
    for key in OPTION_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            values[key] = value
            sources[key] = "command line"
    try:
        return EngineConfig(**validate_options(values, base=Path.cwd())), sources
    except (ValueError, TypeError) as exc:
        raise InvalidInput(
            str(exc),
            kind="configuration",
            hint="Run 'py-roller config show' to inspect settings and their sources; --no-config bypasses the file only.",
        ) from None


def serializable(value):
    return {
        key: str(item) if isinstance(item, Path) else item
        for key, item in value.items()
    }


def save_preferences(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".config-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                serializable(values),
                handle,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def change_preference(path, key, raw=None, *, remove=False):
    if key not in OPTION_KEYS:
        raise InvalidInput(
            f"Unknown configuration key: {key}",
            kind="configuration",
            hint="Run 'py-roller config show' for supported keys. Store credentials in an environment variable or key file.",
        )
    saved = read_preferences(path)
    if remove:
        saved.pop(key, None)
    else:
        value = raw
        if key in BOOL_KEYS or key in {"cpu_threads", "llm_timeout"} or raw == "null":
            try:
                value = json.loads(raw)
            except ValueError:
                raise ValueError(f"Use a JSON boolean or number for {key}") from None
        # A value typed at the terminal is relative to the terminal, not the file.
        saved.update(validate_options({key: value}, base=Path.cwd()))
    save_preferences(path, saved)


def configuration_report(config, sources, path):
    return dict(path=str(path), values=serializable(asdict(config)), sources=sources)
