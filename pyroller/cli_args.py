"""Task-oriented help; advanced engine options remain available explicitly."""

import argparse
from pathlib import Path

from . import __version__


class HelpAll(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        for action in parser._actions:
            if hasattr(action, "full_help"):
                action.help = action.full_help
        parser.print_help()
        parser.exit()


def presentation_options(parser):
    group = parser.add_argument_group("Terminal and saved settings")
    default = argparse.SUPPRESS
    config = group.add_mutually_exclusive_group()
    config.add_argument(
        "--config", type=Path, default=default, help="Use this settings file"
    )
    config.add_argument(
        "--no-config",
        action="store_true",
        default=default,
        help="Ignore saved settings",
    )
    verbosity = group.add_mutually_exclusive_group()
    for name, help_text in (
        ("quiet", "Only print result paths, errors and review reminders"),
        ("verbose", "Show cache, model and stage details"),
        ("debug", "Include redacted exception details"),
    ):
        verbosity.add_argument(
            "--" + name, action="store_true", default=default, help=help_text
        )


def model_options(parser, *, full=True, overrides=True):
    group = parser.add_argument_group("Backend and language")
    group.add_argument(
        "--backend",
        "--alignment-backend",
        dest="alignment_backend",
        choices=["whisper", "llm"],
        help="Recognition backend (default: whisper)",
    )
    group.add_argument(
        "--language",
        choices=["auto", "en", "zh", "zh-en", "mul"],
        help="Profile; auto uses lyric text (default: auto)",
    )
    advanced = parser.add_argument_group("Advanced settings")

    def add(*names, **kwargs):
        description = kwargs.pop("help")
        action = advanced.add_argument(
            *names, help=description if full else argparse.SUPPRESS, **kwargs
        )
        action.full_help = description

    for name, help_text in (
        ("llm-base-url", "OpenAI-compatible API base URL"),
        ("llm-model", "Remote model ID"),
        ("llm-api-key-env", "Environment variable NAME containing the API key"),
        (
            "llm-api-key-file",
            "File containing the API key; takes precedence over the key environment variable",
        ),
        ("llm-timeout", "Request timeout in seconds (default: 300; maximum: 1800)"),
        ("cache-dir", "Model and evidence cache directory"),
    ):
        kind = (
            Path
            if name.endswith("file") or name == "cache-dir"
            else float
            if name == "llm-timeout"
            else str
        )
        add("--" + name, type=kind, help=help_text)
    if overrides:
        add(
            "--whisper-model",
            type=Path,
            help="Local faster-whisper checkpoint directory",
        )
        add("--ctc-model", type=Path, help="Local CTC checkpoint directory")
    return add


def parser():
    root = argparse.ArgumentParser(
        prog="py-roller",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Create timed LRC lyrics from an audio file and plain lyrics.",
        epilog="Start here:\n  py-roller align song.flac lyrics.txt\n  py-roller doctor\n\nFor applications: py-roller run --request request.json (Protocol v2 JSONL).",
    )
    root.add_argument(
        "--version", action="version", version=f"py-roller {__version__} (protocol 2)"
    )
    presentation_options(root)
    commands = root.add_subparsers(dest="command", required=True, title="Commands")
    human = commands.add_parser(
        "align",
        help="Create timed lyrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Match your plain lyrics to a song and write an LRC file.",
        epilog="Examples:\n  py-roller align song.flac lyrics.txt\n  py-roller align song.flac lyrics.txt --mode unordered\n  py-roller align song.flac lyrics.txt --audio-mode vocals -o results/song\n\nUse --help-all for LLM, cache, device and integration options.\nDefaults may be overridden by saved settings and environment variables.",
    )
    human.add_argument("audio", type=Path, help="Audio file")
    human.add_argument(
        "lyrics", type=Path, help="UTF-8 plain lyrics, one sung phrase per line"
    )
    human.add_argument(
        "-o",
        "--output",
        type=Path,
        help="New result DIRECTORY (default: ./py-roller-output/<song>-<unique-id>)",
    )
    human.add_argument(
        "--audio-mode",
        choices=["mix", "vocals"],
        help="Original mix or separated vocals (default: mix)",
    )
    human.add_argument(
        "--mode",
        "--alignment-mode",
        dest="alignment_mode",
        choices=["ordered", "unordered"],
        help="ordered: full sequence with all repeats; unordered: lyric inventory (default: ordered)",
    )
    human.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="No downloads or API requests; reuse saved API responses",
    )
    add = model_options(human, full=False)
    add(
        "--ctc-device",
        choices=["auto", "cpu", "mps"],
        help="CTC compute device (default: auto)",
    )
    add("--cpu-threads", type=int, help="CPU inference threads (default: 4)")
    add(
        "--previews",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write revisable previews (default: enabled; LLM provides only a final snapshot)",
    )
    add(
        "--json-events",
        action="store_true",
        help="Protocol v2 JSONL on stdout instead of human output",
    )
    human.add_argument("--help-all", action=HelpAll, nargs=0, help="Show all options")
    presentation_options(human)
    worker = commands.add_parser("run", help="Application worker: Protocol v2 JSONL")
    worker.add_argument(
        "--request",
        required=True,
        type=Path,
        help="Protocol v2 request JSON file; no CLI configuration overrides",
    )
    doctor = commands.add_parser(
        "doctor", help="Check setup and show next steps without downloading"
    )
    doctor.add_argument("--json", action="store_true", help="Machine-readable report")
    doctor.add_argument(
        "--lyrics", type=Path, help="Resolve the language profile from these lyrics"
    )
    doctor.add_argument(
        "--audio-mode",
        choices=["mix", "vocals"],
        help="Check original-mix or vocals requirements",
    )
    doctor.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Check offline prerequisites, without requiring an API key",
    )
    model_options(doctor)
    presentation_options(doctor)
    models = commands.add_parser("models", help="List, prepare or remove local models")
    models.add_argument("action", choices=["list", "download", "migrate", "remove"])
    models.add_argument(
        "--kind",
        choices=["all", "whisper", "ctc", "ctc-zh", "ctc-mul", "demucs"],
        default="all",
        help="all: task requirements for download/migrate, inventory for list",
    )
    models.add_argument(
        "--audio-mode",
        choices=["mix", "vocals"],
        help="Include Demucs in task preparation only for vocals",
    )
    models.add_argument(
        "--apply",
        action="store_true",
        help="Actually remove models; otherwise only preview",
    )
    models.add_argument(
        "--json", action="store_true", help="Machine-readable inventory"
    )
    models.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override saved offline policy; --no-offline permits downloads",
    )
    # Model management needs selection and paths, not remote API credentials.
    selection = models.add_argument_group("Model selection")
    selection.add_argument(
        "--backend",
        "--alignment-backend",
        dest="alignment_backend",
        choices=["whisper", "llm"],
        help="Prepare models required by this backend",
    )
    selection.add_argument(
        "--language",
        choices=["auto", "en", "zh", "zh-en", "mul"],
        help="auto checks the English base profile without lyrics",
    )
    for name in ("cache-dir", "whisper-model", "ctc-model"):
        selection.add_argument("--" + name, type=Path)
    # Older scripts passed the shared LLM option block to models as well.
    # Accept it without cluttering the model-management help.
    for name in (
        "llm-base-url",
        "llm-model",
        "llm-api-key-env",
        "llm-api-key-file",
        "llm-timeout",
    ):
        kind = (
            Path if name.endswith("file") else float if name == "llm-timeout" else str
        )
        selection.add_argument("--" + name, type=kind, help=argparse.SUPPRESS)
    presentation_options(models)
    config = commands.add_parser(
        "config", help="Save defaults and inspect their sources"
    )
    actions = config.add_subparsers(dest="config_action", required=True)
    for name, description in (
        ("show", "Show effective settings and their sources"),
        ("path", "Print the settings file path"),
        ("set", "Save one setting"),
        ("unset", "Remove one saved setting"),
    ):
        action = actions.add_parser(name, help=description)
        presentation_options(action)
        if name in ("set", "unset"):
            action.add_argument(
                "key", help="Engine option name, e.g. alignment_backend or cache_dir"
            )
        if name == "set":
            action.add_argument("value", help="Value; use true/false for booleans")
        if name == "show":
            action.add_argument(
                "--json", action="store_true", help="Include values and sources as JSON"
            )
    presentation_options(config)
    return root
