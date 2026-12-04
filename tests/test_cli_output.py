import io
import json
from pathlib import Path
import signal
import threading

import pytest

from pyroller import cli, runtime
from pyroller.cli_commands import automatic_output
from pyroller.cli_output import HumanOutput, Redactor, TaskLog, result_lines
from pyroller.protocol import alignment_document
from test_runtime import fake_runtime as _fake_runtime

fake_runtime = _fake_runtime


def test_human_job_creates_default_directory_and_report(
    fake_runtime, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    audio, lyrics = fake_runtime
    # Preserve an existing sidecar, irrespective of automatic result naming.
    sidecar = audio.with_suffix(".lrc")
    sidecar.write_text("original reference")
    assert cli.main(["align", str(audio), str(lyrics)]) == 0
    captured = capsys.readouterr()
    lrc = Path(captured.out.strip())
    assert lrc.is_absolute() and lrc.name == "result.lrc"
    assert lrc.parent.parent == tmp_path / "py-roller-output"
    assert "Profile: en | mode: ordered | backend: whisper | audio: mix" in captured.err
    assert "Input instances: 1; located: 1; unlocated: 0" in captured.err
    assert "accuracy" in captured.err
    assert "\033" not in captured.err
    assert "Input instances" in (lrc.parent / "report.txt").read_text()
    assert (lrc.parent / "runtime.log").is_file()
    assert sidecar.read_text() == "original reference"
    first = lrc.read_bytes()
    assert cli.main(["align", str(audio), str(lyrics), "--quiet"]) == 0
    next_lrc = Path(capsys.readouterr().out.strip())
    assert next_lrc != lrc and next_lrc.read_bytes() == first
    assert not any(
        t.name == "pyroller-terminal" and t.is_alive() for t in threading.enumerate()
    )


def test_unicode_and_space_paths(fake_runtime, tmp_path, capsys):
    audio, lyrics = fake_runtime
    renamed = tmp_path / "歌曲 with spaces.wav"
    audio.rename(renamed)
    output = tmp_path / "我的结果 with spaces"
    assert cli.main(["align", str(renamed), str(lyrics), "-o", str(output)]) == 0
    assert Path(capsys.readouterr().out.strip()) == output / "result.lrc"
    assert (output / "report.txt").is_file()
    assert "歌曲 with spaces" in automatic_output(renamed).name


def test_long_multibyte_song_names_leave_room_for_task_suffix():
    path = automatic_output(Path("歌" * 80 + ".flac"))
    assert len(path.name.encode("utf-8")) < 255


def test_preexisting_output_is_never_logged_into(fake_runtime, tmp_path, capsys):
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "keep"
    marker.write_text("unchanged")
    assert (
        cli.main(["align", *map(str, fake_runtime), "-o", str(output), "--debug"]) == 1
    )
    captured = capsys.readouterr()
    assert captured.out == "" and "Choose a new output directory" in captured.err
    assert list(output.iterdir()) == [marker] and marker.read_text() == "unchanged"


def test_error_before_directory_creation_is_actionable(tmp_path, capsys):
    assert cli.main(["align", str(tmp_path / "missing"), "lyrics"]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "mounted" in captured.err
    assert not (tmp_path / "py-roller-output").exists()


def test_sigterm_cancels_and_restores_original_handler(
    fake_runtime, tmp_path, monkeypatch, capsys
):
    previous = signal.getsignal(signal.SIGTERM)

    def interrupted(path):
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(runtime, "decode_audio", interrupted)
    output = tmp_path / "sigterm"
    assert cli.main(["align", *map(str, fake_runtime), "-o", str(output)]) == 130
    assert signal.getsignal(signal.SIGTERM) == previous
    assert "Cancelled" in capsys.readouterr().err
    assert json.loads((output / "run.json").read_text())["status"] == "cancelled"


def test_bad_lyrics_encoding_fails_without_work(tmp_path, capsys):
    audio, lyrics = tmp_path / "audio.wav", tmp_path / "lyrics.txt"
    audio.write_bytes(b"audio")
    lyrics.write_bytes(b"\xff\xfe")
    assert cli.main(["align", str(audio), str(lyrics)]) == 1
    assert "Save the lyrics as UTF-8" in capsys.readouterr().err


def test_cancel_reports_existing_artifacts_and_stops_renderer(
    fake_runtime, tmp_path, monkeypatch, capsys
):
    class Interrupted:
        def __init__(self, *args):
            pass

        def __iter__(self):
            raise KeyboardInterrupt()

        def close(self):
            pass

    monkeypatch.setattr(runtime, "CTCStream", Interrupted)
    output = tmp_path / "cancelled"
    assert cli.main(["align", *map(str, fake_runtime), "-o", str(output)]) == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Completed evidence windows remain cached" in captured.err
    assert "run.json" in captured.err
    assert "KeyboardInterrupt" in (output / "runtime.log").read_text()
    assert not (output / "result.lrc").exists()
    assert json.loads((output / "run.json").read_text())["status"] == "cancelled"
    assert not any(
        t.name == "pyroller-terminal" and t.is_alive() for t in threading.enumerate()
    )


def test_python_library_chatter_is_logged_and_redacted(
    fake_runtime, tmp_path, monkeypatch, capsys
):
    secret = "private-test-api-key"
    key_file = tmp_path / "key.txt"
    key_file.write_text(secret)
    real = runtime.decode_audio

    def noisy(path):
        import sys

        print("library loaded", file=sys.stderr)
        sys.stdout.write(secret[:8])
        sys.stdout.write(secret[8:] + "\n")
        return real(path)

    monkeypatch.setattr(runtime, "decode_audio", noisy)
    output = tmp_path / "logged"
    assert (
        cli.main(
            [
                "align",
                *map(str, fake_runtime),
                "-o",
                str(output),
                "--llm-api-key-file",
                str(key_file),
                "--verbose",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
    assert "library loaded" not in captured.err
    assert "library loaded" in (output / "runtime.log").read_text()
    assert "[REDACTED]" in (output / "runtime.log").read_text()
    assert secret not in (output / "runtime.log").read_text()
    assert "ctc_cache_hits" in captured.err


def test_debug_error_is_redacted_and_normal_error_has_no_trace(
    fake_runtime, tmp_path, monkeypatch, capsys
):
    secret = "private-debug-key"
    monkeypatch.setenv("CUSTOM_LLM_KEY", secret)

    def fail(path):
        raise RuntimeError("library failed " + secret)

    monkeypatch.setattr(runtime, "decode_audio", fail)
    for index, flags in enumerate(([], ["--debug"])):
        output = tmp_path / f"failure-{index}"
        assert (
            cli.main(
                [
                    "align",
                    *map(str, fake_runtime),
                    "-o",
                    str(output),
                    "--llm-api-key-env",
                    "CUSTOM_LLM_KEY",
                    *flags,
                ]
            )
            == 1
        )
        captured = capsys.readouterr()
        assert secret not in captured.out + captured.err
        assert ("Traceback" in captured.err) == bool(flags)
        assert "[REDACTED]" in captured.err
        assert secret not in (output / "runtime.log").read_text()


class Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize("tty", [False, True])
def test_stage_progress_cache_and_heartbeat_are_truthful(tty, monkeypatch):
    now = [100.0]
    monkeypatch.setattr("pyroller.cli_output.time.monotonic", lambda: now[0])
    stream = Terminal() if tty else io.StringIO()
    ui = HumanOutput(stream)
    ui(
        dict(
            type="progress",
            stage="ctc",
            duration=100,
            audio_available_until=20,
            cached=True,
        )
    )
    assert "20 / 01:40 audio in this stage" in stream.getvalue()
    assert "reused cache" in stream.getvalue()
    original = stream.getvalue()
    now[0] += 0.2
    ui(
        dict(
            type="progress",
            stage="ctc",
            duration=100,
            audio_available_until=24,
            cached=False,
        )
    )
    assert stream.getvalue() == original
    now[0] += 16
    ui.render(heartbeat=True)
    assert "computed" in stream.getvalue()
    ui(dict(type="progress", stage="llm"))
    now[0] += 16
    ui.render(heartbeat=True)
    assert "Waiting for the remote model" in stream.getvalue()
    ui(dict(type="progress", stage="whisper", duration=100, audio_available_until=10))
    assert "00:10 / 01:40" in stream.getvalue()
    ui.close()
    stopped = stream.getvalue()
    now[0] += 20
    ui.render(heartbeat=True)
    assert stream.getvalue() == stopped
    assert ("\033" in stopped) is tty
    assert "%" not in stopped and "ETA" not in stopped


def document(ordered=True, empty=False):
    inventory = [
        dict(line_id="a", text="one", input_line_index=0),
        dict(line_id="b", text="two", input_line_index=1),
    ]
    row = dict(
        inventory[0],
        occurrence_id="1",
        start=1.0,
        end=2.0,
        timing_method="llm_coarse",
        timing_reason="weak_support",
    )
    return alignment_document(
        dict(
            reference_order_used=ordered,
            inventory=inventory,
            occurrences=[] if empty else [row],
            unaligned_lines=[dict(inventory[1], reason="llm_unlocated")],
        ),
        "test",
        10,
    )


def test_result_language_does_not_claim_unordered_repeat_coverage():
    text = "\n".join(result_lines(document(False)))
    assert (
        "Input lyric identities: 2; located performances: 1; unseen identities: 1"
        in text
    )
    assert "cannot reveal how many repeated performances" in text
    assert "Counts are not accuracy" in text
    assert "WARNING: No lyrics were located" in "\n".join(
        result_lines(document(empty=True))
    )


def test_fast_cache_replay_keeps_last_stage_details():
    stream = io.StringIO()
    ui = HumanOutput(stream)
    ui(dict(type="progress", stage="ctc"))
    ui(
        dict(
            type="progress",
            stage="ctc",
            cached=True,
            audio_available_until=30,
            duration=30,
        )
    )
    ui(dict(type="progress", stage="whisper"))
    ui.close()
    assert "00:30 / 00:30 audio in this stage [reused cache]" in stream.getvalue()


@pytest.mark.parametrize("ordered", [True, False])
def test_missing_and_coarse_result_reports_are_complete(
    tmp_path, monkeypatch, capsys, ordered
):
    data = document(ordered)
    audio, lyrics = tmp_path / "audio.wav", tmp_path / "lyrics"
    audio.write_bytes(b"audio")
    lyrics.write_text("one\ntwo")

    def fake_align(audio, lyrics, output, config, emit, **kwargs):
        output.mkdir()
        emit(dict(type="progress", stage="preflight", output_ready=True))
        (output / "result.lrc").write_text("[00:01.00] one\n")
        emit(dict(type="completed", metrics=dict(total_seconds=2.5)))
        return data

    monkeypatch.setattr(cli, "align", fake_align)
    output = tmp_path / "output"
    assert (
        cli.main(
            [
                "align",
                str(audio),
                str(lyrics),
                "-o",
                str(output),
                "--mode",
                "ordered" if ordered else "unordered",
                "--quiet",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert captured.out == str(output / "result.lrc") + "\n"
    assert "Review needed" in captured.err and "Profile:" not in captured.err
    report = (output / "report.txt").read_text()
    assert "two [llm_unlocated]" in report
    assert "1.00s: one [weak_support]" in report
    assert "2.5s" in report


def test_task_log_cannot_write_existing_directory_without_engine_ownership(tmp_path):
    log = TaskLog(tmp_path, Redactor())
    log.write("preflight error\n")
    log.finish()
    assert not list(tmp_path.iterdir())


def test_json_events_remain_pure_and_skip_human_artifacts(
    fake_runtime, tmp_path, capsys
):
    output = tmp_path / "events-only"
    assert (
        cli.main(["align", *map(str, fake_runtime), "-o", str(output), "--json-events"])
        == 0
    )
    events = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert events[0]["type"] == "started" and events[-1]["type"] == "completed"
    assert sum(e["type"] in ("completed", "failed", "cancelled") for e in events) == 1
    assert (
        not (output / "report.txt").exists() and not (output / "runtime.log").exists()
    )


def test_human_llm_offline_retains_coarse_timing(
    fake_runtime, tmp_path, monkeypatch, capsys
):
    from pyroller.llm import pipeline

    def cached(config, request, output, validate, *, on_progress=None):
        on_progress(dict(type="progress", stage="llm", cached=True))
        parsed = validate(
            dict(
                instances=[
                    dict(
                        line=0,
                        status="matched",
                        source="acoustic",
                        first=0,
                        last=0,
                        start=2.0,
                    )
                ]
            )
        )
        return parsed, dict(llm_api_seconds=0.0, llm_cache_hits=1)

    monkeypatch.setattr(pipeline, "complete", cached)
    output = tmp_path / "llm"
    assert (
        cli.main(
            [
                "align",
                *map(str, fake_runtime),
                "-o",
                str(output),
                "--backend",
                "llm",
                "--llm-base-url",
                "https://example.test/v1",
                "--llm-model",
                "test",
                "--offline",
            ]
        )
        == 0
    )
    assert Path(capsys.readouterr().out.strip()) == output / "result.lrc"
    assert (
        json.loads((output / "alignment.json").read_text())["alignment_backend"]
        == "llm"
    )
