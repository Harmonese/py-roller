import io
import json
from types import SimpleNamespace

import pytest

from pyroller import cli, doctor
from pyroller.backends import catalog, llm
from pyroller.cli_output import HumanOutput
from pyroller.config import EngineConfig
from pyroller.errors import (
    InvalidInput,
    MissingDependency,
    MissingResource,
    OperationFailed,
)
from pyroller.protocol import error_code


@pytest.mark.parametrize(
    "language,kind,expected",
    [
        ("zh", "ctc-zh", "ctc-zh"),
        ("mul", "ctc-mul", "ctc-mul"),
        ("zh", "ctc", "ctc-zh"),
        ("en", "ctc-mul", "ctc-mul"),
    ],
)
def test_explicit_language_model_lists_are_never_filtered_out(
    tmp_path, capsys, language, kind, expected
):
    assert (
        cli.main(
            [
                "models",
                "list",
                "--kind",
                kind,
                "--language",
                language,
                "--cache-dir",
                str(tmp_path),
                "--json",
            ]
        )
        == 0
    )
    rows = json.loads(capsys.readouterr().out)["models"]
    assert len(rows) == 1 and rows[0]["actual_kind"] == expected
    assert expected in rows[0]["managed_path"]


def test_legacy_shared_llm_model_options_still_parse_without_api_calls(
    tmp_path, capsys
):
    assert (
        cli.main(
            [
                "models",
                "list",
                "--json",
                "--cache-dir",
                str(tmp_path),
                "--llm-base-url",
                "https://example.test/v1",
                "--llm-model",
                "test",
                "--llm-api-key-env",
                "MISSING_KEY",
                "--llm-timeout",
                "30",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["type"] == "models"


@pytest.mark.parametrize(
    "backend,audio,expected",
    [
        ("whisper", "mix", ["whisper", "ctc"]),
        ("whisper", "vocals", ["whisper", "ctc", "demucs"]),
        ("llm", "mix", ["ctc"]),
        ("llm", "vocals", ["ctc", "demucs"]),
    ],
)
def test_download_requirements_follow_task(
    tmp_path, monkeypatch, capsys, backend, audio, expected
):
    seen = []
    monkeypatch.setattr(
        catalog, "resolve_model", lambda kind, cfg: seen.append((kind, cfg.language))
    )
    assert (
        cli.main(
            [
                "models",
                "download",
                "--backend",
                backend,
                "--audio-mode",
                audio,
                "--language",
                "zh",
                "--cache-dir",
                str(tmp_path),
                "--json",
            ]
        )
        == 0
    )
    assert seen == [(kind, "zh") for kind in expected]
    json.loads(capsys.readouterr().out)


def test_model_removal_still_requires_apply_and_keeps_evidence(tmp_path, capsys):
    cfg = EngineConfig(cache_dir=tmp_path)
    target = catalog.model_directory("ctc", cfg)
    target.mkdir(parents=True)
    (target / "placeholder").write_text("incomplete model")
    evidence = tmp_path / "ctc/evidence.npy"
    evidence.parent.mkdir()
    evidence.write_bytes(b"keep")
    args = ["models", "remove", "--kind", "ctc", "--cache-dir", str(tmp_path)]
    assert cli.main(args) == 0
    assert "Would remove" in capsys.readouterr().out
    assert target.is_dir()
    assert cli.main(args + ["--apply"]) == 0
    assert not target.exists() and evidence.read_bytes() == b"keep"


def test_doctor_auto_uses_lyrics_but_names_no_lyrics_baseline(
    tmp_path, monkeypatch, capsys
):
    seen = []

    def inspect(config):
        seen.append(config)
        return dict(ready=True, checks=[], models=[])

    monkeypatch.setattr(doctor, "inspect", inspect)
    lyrics = tmp_path / "歌词.txt"
    lyrics.write_text("流水线上的我们", encoding="utf-8")
    assert cli.main(["doctor", "--lyrics", str(lyrics), "--offline", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (
        report["language"] == "zh"
        and report["offline"]
        and not report["base_profile_only"]
    )
    assert seen[-1].language == "zh" and seen[-1].offline
    assert cli.main(["doctor"]) == 0
    assert "auto checks the English base profile" in capsys.readouterr().out


def test_offline_llm_doctor_never_requires_key_or_whisper(tmp_path, monkeypatch):
    imported = []

    def imported_module(name):
        imported.append(name)
        return SimpleNamespace(__version__="test")

    monkeypatch.setattr(doctor.importlib, "import_module", imported_module)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/test/ffmpeg")
    monkeypatch.setattr(
        llm, "key_for", lambda cfg: pytest.fail("offline doctor read a key")
    )
    config = EngineConfig(
        cache_dir=tmp_path,
        language="zh",
        alignment_backend="llm",
        offline=True,
        llm_base_url="https://example.test/v1",
        llm_model="test",
    )
    report = doctor.inspect(config)
    assert not any(name == "faster_whisper" for name in imported)
    assert not any(row["name"] == "llm.credentials" for row in report["checks"])
    required = [m["actual_kind"] for m in report["models"] if m["required"]]
    assert required == ["ctc-zh"]
    assert report["runtime_ok"] and not report["ready"]


def test_doctor_shows_blockers_and_runnable_model_command(
    tmp_path, monkeypatch, capsys
):
    def inspect(config):
        return dict(
            ready=False,
            checks=[dict(name="ffmpeg", ok=False, detail=None)],
            models=[
                dict(
                    kind="ctc",
                    actual_kind="ctc-zh",
                    required=True,
                    available=False,
                    managed_path=str(tmp_path / "model"),
                )
            ],
        )

    monkeypatch.setattr(doctor, "inspect", inspect)
    assert (
        cli.main(
            [
                "doctor",
                "--language",
                "zh",
                "--cache-dir",
                str(tmp_path / "cache with spaces"),
            ]
        )
        == 1
    )
    text = capsys.readouterr().out
    assert "Not ready" in text and "brew install ffmpeg" in text
    assert "models download" in text and "--language zh" in text
    assert "'" + str(tmp_path / "cache with spaces") + "'" in text


@pytest.mark.parametrize(
    "error,expected",
    [
        (InvalidInput, "invalid_input"),
        (MissingResource, "file_not_found"),
        (MissingDependency, "dependency_missing"),
        (OperationFailed, "execution_failed"),
    ],
)
def test_actionable_errors_keep_protocol_categories(error, expected):
    exc = error("message", kind="specific_reason", hint="next step")
    assert error_code(exc) == expected


@pytest.mark.parametrize(
    "status,kind",
    [
        (401, "llm_authentication"),
        (403, "llm_authentication"),
        (429, "llm_rate_limit"),
        (503, "llm_http"),
    ],
)
def test_api_errors_retain_actionable_category(tmp_path, monkeypatch, status, kind):
    from urllib.error import HTTPError

    monkeypatch.setenv("PYROLLER_TEST_KEY", "fake-test-key")
    config = EngineConfig(
        cache_dir=tmp_path,
        llm_base_url="https://example.test/v1",
        llm_model="test",
        llm_api_key_env="PYROLLER_TEST_KEY",
    )

    def fail(*args, **kwargs):
        raise HTTPError(
            "https://example.test",
            status,
            "failure",
            {},
            io.BytesIO(b"body fake-test-key"),
        )

    monkeypatch.setattr(llm, "open_request", fail)
    with pytest.raises(OperationFailed) as exc:
        llm.complete(config, {}, tmp_path / "request", lambda x: x)
    assert exc.value.kind == kind and exc.value.hint
    assert "fake-test-key" not in (tmp_path / "request/error.json").read_text()


def test_transport_timeout_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setenv("PYROLLER_TEST_KEY", "fake-test-key")

    def fail(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(llm, "open_request", fail)
    config = EngineConfig(
        cache_dir=tmp_path,
        llm_base_url="https://example.test/v1",
        llm_model="test",
        llm_api_key_env="PYROLLER_TEST_KEY",
    )
    with pytest.raises(OperationFailed) as exc:
        llm.complete(config, {}, tmp_path / "request", lambda x: x)
    assert exc.value.kind == "llm_timeout" and "--llm-timeout" in exc.value.hint


def test_renderer_stops_heartbeat_on_failure():
    ui = HumanOutput(io.StringIO())
    ui.start()
    ui(dict(type="progress", stage="llm"))
    ui(dict(type="failed"))
    ui.close()
    assert not ui.thread.is_alive()
