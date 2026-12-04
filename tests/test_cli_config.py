import json
import subprocess
import sys

import pytest

from pyroller import cli
from pyroller.cli_config import ENVIRONMENT, config_path, resolve_options
from pyroller.config import EngineConfig
from pyroller.protocol import load_request


@pytest.fixture(autouse=True)
def no_config_environment(monkeypatch):
    for name in ENVIRONMENT.values():
        monkeypatch.delenv(name, raising=False)


def saved(value, path=None):
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def options(*arguments):
    return resolve_options(
        cli.parser().parse_args(["align", "audio", "lyrics", *arguments])
    )


def test_configuration_priority_and_sources(tmp_path, monkeypatch):
    path = saved(dict(alignment_mode="unordered", language="zh", cache_dir="cache"))
    monkeypatch.setenv("PYROLLER_ALIGNMENT_MODE", "ordered")
    monkeypatch.setenv("PYROLLER_CACHE_DIR", str(tmp_path / "env-cache"))
    config, sources = options()
    assert config.alignment_mode == "ordered"
    assert config.language == "zh"
    assert config.cache_dir == tmp_path / "env-cache"
    assert sources["alignment_mode"] == "PYROLLER_ALIGNMENT_MODE"
    assert sources["language"] == str(path)
    config, sources = options(
        "--mode", "unordered", "--cache-dir", str(tmp_path / "cli-cache")
    )
    assert (
        config.alignment_mode == "unordered"
        and config.cache_dir == tmp_path / "cli-cache"
    )
    assert sources["alignment_mode"] == "command line"
    config, sources = options("--no-config")
    assert config.language == "auto" and config.cache_dir == tmp_path / "env-cache"
    assert sources["language"] == "default"


def test_paths_use_file_directory_and_set_uses_current_directory(
    tmp_path, monkeypatch, capsys
):
    path = saved(
        dict(cache_dir="cache", llm_api_key_file="secret.txt"),
        tmp_path / "preferences/settings.json",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    config, _ = options("--config", str(path))
    assert config.cache_dir == path.parent / "cache"
    assert config.llm_api_key_file == path.parent / "secret.txt"
    assert (
        cli.main(
            ["config", "set", "cache_dir", "relative cache", "--config", str(path)]
        )
        == 0
    )
    assert json.loads(path.read_text())["cache_dir"] == str(
        elsewhere / "relative cache"
    )
    assert cli.main(["config", "show", "--config", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["sources"]["cache_dir"] == str(path)


@pytest.mark.parametrize(
    "key,value,flag,expected",
    [
        ("offline", True, "--no-offline", False),
        ("offline", False, "--offline", True),
        ("previews", False, "--previews", True),
        ("previews", True, "--no-previews", False),
    ],
)
def test_boolean_preferences_are_reversible(key, value, flag, expected):
    saved({key: value})
    config, _ = options(flag)
    assert getattr(config, key) is expected


@pytest.mark.parametrize(
    "text",
    [
        '{"unknown": 1}',
        '{"offline": "false"}',
        '{"previews": 0}',
        '{"cpu_threads": true}',
        '{"cpu_threads": 0}',
        '{"cache_dir": null}',
        '{"llm_timeout": NaN}',
        '{"llm_timeout": 1801}',
        '{"language": "xx"}',
        '{"alignment_backend": "ctc-llm"}',
        '{"language": "zh", "language": "en"}',
        "[]",
        "{broken",
        '{"llm_api_key": "secret"}',
    ],
)
def test_invalid_config_is_rejected_without_side_effects(text, tmp_path, capsys):
    path = config_path()
    path.parent.mkdir(parents=True)
    path.write_text(text)
    assert cli.main(["models", "list", "--json"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["code"] == "invalid_input"
    assert "Invalid configuration file" in captured.err
    assert path.read_text() == text
    # Users can still find the file, then bypass it to repair setup.
    assert cli.main(["config", "path"]) == 0
    assert (
        cli.main(
            [
                "models",
                "list",
                "--no-config",
                "--json",
                "--cache-dir",
                str(tmp_path / "cache"),
            ]
        )
        == 0
    )


def test_bad_encoding_and_missing_explicit_config(tmp_path, capsys):
    path = config_path()
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff\xfe")
    assert cli.main(["config", "show"]) == 1
    assert "configuration file" in capsys.readouterr().err
    assert cli.main(["config", "show", "--config", str(tmp_path / "missing")]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_config_set_unset_validates_and_does_not_save_secret(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["config", "set", "previews", "false"]) == 0
    assert cli.main(["config", "set", "llm_api_key_file", "key file.txt"]) == 0
    original = config_path().read_text()
    assert json.loads(original) == dict(
        previews=False, llm_api_key_file=str(tmp_path / "key file.txt")
    )
    for key, value in (
        ("llm_api_key", "do-not-store-secret"),
        ("offline", "yes"),
        ("cpu_threads", "0"),
    ):
        assert cli.main(["config", "set", key, value]) == 1
        assert config_path().read_text() == original
    assert cli.main(["config", "unset", "llm_api_key_file"]) == 0
    assert json.loads(config_path().read_text()) == {"previews": False}
    assert cli.main(["config", "unset", "previews"]) == 0
    assert json.loads(config_path().read_text()) == {}
    assert not list(config_path().parent.glob(".config-*"))
    assert "do-not-store-secret" not in capsys.readouterr().out


def test_environment_override_explained_after_save(monkeypatch, capsys):
    monkeypatch.setenv("PYROLLER_ALIGNMENT_BACKEND", "whisper")
    assert cli.main(["config", "set", "alignment_backend", "llm"]) == 0
    assert "PYROLLER_ALIGNMENT_BACKEND currently overrides" in capsys.readouterr().out


def test_saved_preferences_do_not_change_python_or_worker(tmp_path, monkeypatch):
    saved(
        dict(
            alignment_backend="llm",
            language="zh",
            offline=True,
            alignment_mode="unordered",
        )
    )
    monkeypatch.setenv("PYROLLER_CACHE_DIR", str(tmp_path / "cli-only-cache"))
    assert EngineConfig().alignment_backend == "whisper"
    assert EngineConfig().language == "auto"
    assert EngineConfig().cache_dir != tmp_path / "cli-only-cache"
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            dict(
                protocol_version=2,
                request_id="settings-isolation",
                audio="a",
                lyrics="b",
                output="out",
                options={},
            )
        )
    )
    config = load_request(request).config
    assert config.alignment_backend == "whisper" and config.alignment_mode == "ordered"
    assert config.language == "auto" and not config.offline


@pytest.mark.parametrize(
    "arguments",
    [
        ["--no-config", "run", "--request", "x"],
        ["run", "--request", "x", "--config", "x"],
        ["--quiet", "align", "a", "b", "--debug"],
        ["--config", "x", "align", "a", "b", "--no-config"],
    ],
)
def test_conflicting_or_worker_overrides_are_syntax_errors(arguments):
    with pytest.raises(SystemExit) as exc:
        cli.main(arguments)
    assert exc.value.code == 2


def test_help_and_config_commands_are_lightweight():
    code = """
import sys
from pyroller.cli import main
for argv in (['--help'], ['align', '--help'], ['align', '--help-all'], ['config', 'show'], ['config', 'path'], ['models', 'list']):
    try:
        main(argv)
    except SystemExit as exc:
        assert exc.code == 0
assert 'torch' not in sys.modules
assert 'faster_whisper' not in sys.modules
"""
    process = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert process.returncode == 0, process.stderr


def test_help_layers_and_no_arguments(capsys):
    assert cli.main([]) == 2
    assert "py-roller align song.flac lyrics.txt" in capsys.readouterr().out
    for flag, advanced in (("--help", False), ("--help-all", True)):
        with pytest.raises(SystemExit) as exc:
            cli.main(["align", flag])
        assert exc.value.code == 0
        text = capsys.readouterr().out
        assert ("--llm-model" in text) is advanced
        assert "--mode" in text and "ordered" in text


def test_new_and_old_option_names_agree():
    for arguments in (
        ("--mode", "unordered", "--backend", "llm"),
        ("--alignment-mode", "unordered", "--alignment-backend", "llm"),
    ):
        config, _ = options(*arguments)
        assert (
            config.alignment_mode == "unordered" and config.alignment_backend == "llm"
        )
