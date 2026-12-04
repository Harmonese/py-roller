"""Human command operations; machine worker configuration stays request-owned."""

from dataclasses import replace
from datetime import datetime
import os
from pathlib import Path
import shlex
import uuid

from . import __version__
from .cli_config import (
    ENVIRONMENT,
    change_preference,
    config_path,
    configuration_report,
    resolve_options,
)
from .errors import InvalidInput, MissingResource


def automatic_output(audio):
    stem = (
        "".join(c if c.isalnum() or c in "-_ " else "_" for c in audio.stem).strip(
            ". "
        )[:80]
        or "song"
    )
    # Leave room for the timestamp/identifier on filesystems with byte limits.
    stem = stem.encode("utf-8")[:160].decode("utf-8", errors="ignore")
    identity = (
        datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    return (Path.cwd() / "py-roller-output" / f"{stem}-{identity}").resolve()


def read_lyrics(path):
    if not path.is_file():
        raise MissingResource(
            f"Lyrics file does not exist: {path}",
            kind="lyrics_missing",
            hint="Choose a UTF-8 plain lyrics file, one sung phrase per line.",
        )
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeError as exc:
        raise InvalidInput(
            f"Lyrics file is not valid UTF-8: {path}",
            kind="lyrics_encoding",
            hint="Save the lyrics as UTF-8 plain text and try again.",
        ) from exc


def prepare_alignment(args, config):
    from .language import resolve_language
    from .lyrics import lyric_inventory

    audio, lyrics = (p.expanduser().resolve() for p in (args.audio, args.lyrics))
    output = (
        args.output.expanduser().resolve() if args.output else automatic_output(audio)
    )
    if not audio.is_file():
        raise MissingResource(
            f"Audio does not exist: {audio}",
            kind="audio_missing",
            hint="Check the audio path and that its volume is mounted.",
        )
    text = read_lyrics(lyrics)
    lyric_inventory(text)
    language = resolve_language(text, config.language)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    return audio, lyrics, output, replace(config, language=language)


def task_banner(ui, audio, lyrics, output, config):
    from .backends.catalog import local_model, model_kind, required_models

    ui.line(f"Audio: {audio}\nLyrics: {lyrics}\nOutput: {output}")
    ui.line(
        f"Profile: {config.language} | mode: {config.alignment_mode} | backend: {config.alignment_backend} | audio: {config.audio_mode}"
    )
    if config.offline:
        ui.line(
            "Offline: downloads and API requests are disabled. Local inference may still run."
        )
    if config.alignment_backend == "llm":
        ui.line(
            f"LLM: {config.llm_model or '(not set)'} at {config.llm_base_url or '(not set)'}"
        )
        if not config.offline:
            ui.line(
                "A remote API request may be made; saved matching responses are reused when available."
            )
    if ui.verbose:
        ui.line(f"Cache: {config.cache_dir}")
    for kind in required_models(config):
        path = local_model(kind, config)
        actual = model_kind(kind, config)
        if path is None:
            action = (
                "unavailable offline"
                if config.offline
                else "will download if computation is needed"
            )
            ui.line(f"Model {actual}: missing, {action}; cache: {config.cache_dir}")
        elif ui.verbose:
            ui.line(f"Model {actual}: {path}")


def configure(args):
    path = config_path(getattr(args, "config", None))
    if args.config_action == "path":
        return str(path)
    if args.config_action in ("set", "unset"):
        if getattr(args, "no_config", False):
            raise ValueError("--no-config cannot be used with config set/unset")
        change_preference(
            path,
            args.key,
            getattr(args, "value", None),
            remove=args.config_action == "unset",
        )
        message = (
            f"Saved {args.key} to {path}"
            if args.config_action == "set"
            else f"Removed saved {args.key} from {path}"
        )
        name = ENVIRONMENT.get(args.key)
        if name and name in os.environ:
            message += f"\nNote: {name} currently overrides this setting."
        return message
    config, sources = resolve_options(args)
    return configuration_report(config, sources, path)


def doctor_report(args, config):
    from .doctor import inspect
    from .language import resolve_language

    base_profile = config.language == "auto" and not args.lyrics
    if args.lyrics:
        config = replace(
            config,
            language=resolve_language(
                read_lyrics(args.lyrics.expanduser().resolve()), config.language
            ),
        )
    elif base_profile:
        config = replace(config, language="en")
    report = inspect(config)
    report.update(
        language=config.language, base_profile_only=base_profile, offline=config.offline
    )
    return report, config


def setup_command(config):
    args = [
        "py-roller",
        "--no-config",
        "models",
        "download",
        "--backend",
        config.alignment_backend,
        "--language",
        config.language,
        "--audio-mode",
        config.audio_mode,
        "--cache-dir",
        str(config.cache_dir),
    ]
    if config.whisper_model:
        args.extend(["--whisper-model", str(config.whisper_model)])
    if config.ctc_model:
        args.extend(["--ctc-model", str(config.ctc_model)])
    return shlex.join(args)


def show_doctor(ui, report, config):
    ui.line(
        "Ready for the selected configuration."
        if report["ready"]
        else "Not ready: resolve the items below before alignment.",
        always=True,
    )
    ui.line(
        f"Checked profile: {report['language']}; backend: {config.alignment_backend}; audio: {config.audio_mode}"
    )
    if report["base_profile_only"]:
        ui.line(
            "No lyrics supplied: auto checks the English base profile. Use doctor --lyrics FILE for a song-specific profile."
        )
    checks = report["checks"]
    for check in checks:
        if not check["ok"] or ui.verbose:
            ui.line(
                f"{'OK' if check['ok'] else 'BLOCKED'} {check['name']}: {check['detail']}",
                always=not check["ok"],
            )
    for model in report["models"]:
        if model.get("required") and not model["available"]:
            ui.line(
                f"MISSING {model.get('actual_kind', model['kind'])}: {model['managed_path']}",
                always=True,
            )
    failed = {c["name"] for c in checks if not c["ok"]}
    if "ffmpeg" in failed:
        ui.line(
            "Next: install FFmpeg (macOS: brew install ffmpeg) and ensure it is on PATH.",
            always=True,
        )
    if failed & {"demucs", "torchaudio"}:
        ui.line(
            "Next: install the vocals extra: pip install 'py-roller[vocals]'.",
            always=True,
        )
    if failed & {"phonemizer", "langid", "espeak-ng"}:
        ui.line(
            "Next: pip install 'py-roller[mul]' and install espeak-ng (macOS: brew install espeak-ng).",
            always=True,
        )
    if failed & {
        "torch",
        "transformers",
        "numpy",
        "cmudict",
        "native_ctc",
        "opencc",
        "pypinyin",
        "faster-whisper",
    }:
        ui.line(
            "Next: repair this Python installation with pip install --force-reinstall py-roller, then rerun doctor.",
            always=True,
        )
    if "llm.configuration" in failed:
        ui.line(
            "Next: set llm_base_url and llm_model with py-roller config set, or pass --llm-base-url and --llm-model.",
            always=True,
        )
    if "llm.credentials" in failed:
        ui.line(
            f"Next: set {config.llm_api_key_env}, or configure llm_api_key_file. Do not put the key itself in CLI arguments.",
            always=True,
        )
    if "llm.https" in failed:
        ui.line(
            "Next: use a Python installation with SSL support for online API requests.",
            always=True,
        )
    if any(m.get("required") and not m["available"] for m in report["models"]):
        ui.line(
            f"Next: prepare the missing models while online:\n  {setup_command(config)}",
            always=True,
        )
    ui.line(
        "This checks local prerequisites, not API connectivity, model quality or available device memory."
    )
    if config.offline and config.alignment_backend == "llm":
        ui.line(
            "Offline LLM alignment also needs the exact saved response for the song; doctor does not verify that cache."
        )


def model_operations(args, config, ui):
    from .backends.catalog import (
        model_kind,
        required_models,
        resolve_model,
        migrate_model,
        remove_model,
    )
    from .doctor import model_inventory

    if args.apply and args.action != "remove":
        raise ValueError("--apply is only valid for models remove")
    inventory = model_inventory(config)
    if args.kind != "all":
        inventory = [
            m
            for m in inventory
            if m["kind"] == args.kind or m.get("actual_kind") == args.kind
        ]
    operations = []
    kinds = required_models(config) if args.kind == "all" else (args.kind,)
    if args.action == "remove" and args.kind == "all":
        kinds = (
            ("whisper", "ctc", "demucs")
            if config.alignment_backend == "whisper"
            else ("ctc", "demucs")
        )
    for kind in kinds if args.action != "list" else ():
        actual = model_kind(kind, config)
        row = next(
            (
                m
                for m in inventory
                if m["kind"] == kind or m.get("actual_kind") == actual
            ),
            None,
        )
        if args.action in ("download", "migrate"):
            ui.line(
                f"{args.action.capitalize()} {actual}: {'already available' if row and row['available'] else 'preparing'}"
            )
            ui(
                dict(
                    type="progress",
                    stage="models",
                    operation=args.action,
                    model_kind=actual,
                )
            )
            path = (
                resolve_model(kind, config)
                if args.action == "download"
                else migrate_model(kind, config)
            )
            if args.action == "migrate":
                operations.append(
                    dict(
                        kind=kind,
                        path=str(path) if path else None,
                        migrated=path is not None,
                    )
                )
        else:
            path = remove_model(kind, config, args.apply)
            operations.append(dict(kind=kind, path=str(path), applied=args.apply))
    current = model_inventory(config)
    if args.kind != "all":
        current = [
            m
            for m in current
            if m["kind"] == args.kind or m.get("actual_kind") == args.kind
        ]
    return dict(
        protocol_version=2,
        engine="py-roller",
        engine_version=__version__,
        type="models",
        models=current,
        operations=operations,
    )


def show_models(ui, report):
    purposes = {
        "whisper": "lyric recognition",
        "ctc": "English timing",
        "ctc-zh": "Mandarin timing",
        "ctc-mul": "multilingual phoneme timing",
        "demucs": "vocal separation",
    }
    for model in report["models"]:
        actual = model.get("actual_kind", model["kind"])
        ui.line(
            f"{actual}: {purposes.get(actual, actual)} | {'available' if model['available'] else 'not downloaded'}\n  {model['path'] or model['managed_path']}"
        )
        if model.get("legacy_path"):
            ui.line(f"  Migration source: {model['legacy_path']}")
        if ui.verbose:
            ui.line(f"  {model['repo']} [{model['revision']}]")
    for operation in report["operations"]:
        if "applied" in operation:
            ui.line(
                f"{'Removed' if operation['applied'] else 'Would remove'}: {operation['path']}"
            )
        elif not operation["migrated"]:
            ui.line(
                f"No known migration source for {operation['kind']}; no files were changed."
            )
    if any("applied" in o and not o["applied"] for o in report["operations"]):
        ui.line(
            "Preview only. Add --apply to remove these managed models. External models, shared legacy caches and inference evidence are retained."
        )
