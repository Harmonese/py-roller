import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pyroller import preflight, runtime
from pyroller.backends import llm
from pyroller.backends.ctc import CTCStream
from pyroller.config import EngineConfig
from test_runtime import fake_runtime as _fake_runtime_fixture

fake_runtime = _fake_runtime_fixture


def config(tmp_path, **kwargs):
    return EngineConfig(
        alignment_backend="llm",
        llm_base_url="https://provider.test/v1",
        llm_model="test",
        cache_dir=tmp_path / "cache",
        **kwargs,
    )


@pytest.mark.parametrize("problem", ["base_url", "model", "key", "key_file"])
def test_invalid_llm_setup_fails_before_decode_models_or_separation(
    fake_runtime, tmp_path, monkeypatch, problem
):
    cfg = config(
        tmp_path, audio_mode="vocals", llm_api_key_env="PYROLLER_TEST_MISSING_KEY"
    )
    monkeypatch.delenv(cfg.llm_api_key_env, raising=False)
    if problem in ("base_url", "model"):
        cfg = replace(cfg, **{"llm_" + problem: None})
    elif problem == "key_file":
        cfg = replace(cfg, llm_api_key_file=tmp_path / "absent-key")

    def forbidden(*args, **kwargs):
        pytest.fail("Expensive work happened before configuration failure")

    for name in ("decode_audio", "resolve_model", "separate", "CTCStream"):
        monkeypatch.setattr(runtime, name, forbidden)
    events = []
    with pytest.raises(ValueError, match="LLM"):
        runtime.align(*fake_runtime, tmp_path / "out", cfg, on_event=events.append)
    assert not (tmp_path / "out").exists()
    assert [e["type"] for e in events] == ["started", "failed"]


def test_preflight_checks_dependencies_without_loading_weights(tmp_path, monkeypatch):
    imported = []
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(preflight.importlib, "import_module", imported.append)
    preflight.check_runtime_dependencies(config(tmp_path))
    assert imported == ["torch", "transformers", "pyroller.hybrid._alignment"]
    imported.clear()
    preflight.check_runtime_dependencies(EngineConfig(audio_mode="vocals"))
    assert (
        "faster_whisper" in imported
        and "demucs" in imported
        and "torchaudio" in imported
    )
    monkeypatch.setattr(preflight.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="FFmpeg"):
        preflight.check_runtime_dependencies(config(tmp_path))


def test_invalid_explicit_model_checked_before_work(
    fake_runtime, tmp_path, monkeypatch
):
    def forbidden(*args):
        pytest.fail("Decode should not run")

    monkeypatch.setattr(runtime, "decode_audio", forbidden)
    with pytest.raises(ValueError, match="Incomplete ctc"):
        runtime.align(
            *fake_runtime,
            tmp_path / "out",
            EngineConfig(ctc_model=tmp_path / "incomplete"),
        )


def test_cached_response_can_be_used_online_without_key(
    fake_runtime, tmp_path, monkeypatch
):
    monkeypatch.setenv("PYROLLER_TEST_KEY", "test-key")
    cfg = config(tmp_path, llm_api_key_env="PYROLLER_TEST_KEY")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, *args):
            return json.dumps(
                dict(
                    choices=[
                        dict(
                            finish_reason="stop",
                            message=dict(
                                content=json.dumps(
                                    dict(
                                        instances=[
                                            dict(
                                                line=0,
                                                status="matched",
                                                source="acoustic",
                                                start=1.8,
                                                first=0,
                                                last=0,
                                            )
                                        ]
                                    )
                                )
                            ),
                        )
                    ]
                )
            ).encode()

    monkeypatch.setattr(llm, "open_request", lambda *args, **kwargs: Response())
    first = runtime.align(*fake_runtime, tmp_path / "first", cfg)
    monkeypatch.delenv("PYROLLER_TEST_KEY")

    def no_network(*args, **kwargs):
        pytest.fail("Replay sent a request")

    monkeypatch.setattr(llm, "open_request", no_network)
    original = runtime.CTCStream

    class CachedCTC(original):
        def __init__(self, *args, cache_only=False):
            assert cache_only
            super().__init__(*args)

        def __iter__(self):
            for block in super().__iter__():
                yield dict(block, cached=True)

    monkeypatch.setattr(runtime, "CTCStream", CachedCTC)

    def resolve(kind, settings):
        assert settings.offline and kind == "ctc"
        return tmp_path

    monkeypatch.setattr(runtime, "resolve_model", resolve)
    again = runtime.align(*fake_runtime, tmp_path / "again", cfg)
    assert first["lines"] == again["lines"]
    run = json.loads((tmp_path / "again/run.json").read_text())
    assert run["llm_cache_only"] and not run["config"]["offline"]
    assert run["metrics"]["llm_cache_hits"] == 1


def test_cache_only_ctc_cannot_fall_back_to_inference(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="test"))
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(__version__="test")
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            dict(pad_token_id=0, vocab_size=2, conv_kernel=[10], conv_stride=[5])
        )
    )
    (model / "vocab.json").write_text(json.dumps({"<pad>": 0, "A": 1}))
    (model / "pytorch_model.bin").write_bytes(b"unloaded")
    cfg = replace(config(tmp_path), ctc_device="cpu")
    stream = CTCStream(np.zeros(100), "audio", model, cfg, "a", cache_only=True)
    monkeypatch.setattr(
        stream, "prepare", lambda: pytest.fail("Inference was attempted")
    )
    with pytest.raises(FileNotFoundError, match="CTC cache is incomplete"):
        list(stream)
    for start in range(0, stream.total_frames, stream.hop):
        end = min(start + stream.hop, stream.total_frames)
        np.save(
            stream.cache / f"{start:09d}-{end:09d}.npy",
            np.log(np.tile([0.9, 0.1], (end - start, 1))),
        )
    assert all(block["cached"] for block in stream)


def test_offline_preflight_never_reads_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr(
        llm, "key_for", lambda *args: pytest.fail("Offline credentials read")
    )
    assert llm.preflight(replace(config(tmp_path), offline=True)) is False


def test_cache_only_separation_never_starts_demucs(tmp_path, monkeypatch):
    import importlib.metadata
    from pyroller.backends import separation
    from pyroller.hybrid.io import save_json, sha256

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "test")
    monkeypatch.setattr(
        separation, "_run_demucs", lambda *args: pytest.fail("Demucs started")
    )
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    cfg = replace(config(tmp_path), audio_mode="vocals")
    with pytest.raises(FileNotFoundError, match="separation cache is incomplete"):
        separation.separate(audio, cfg, lambda event: None, cache_only=True)
    folder = next((cfg.cache_dir / "separation").iterdir())
    target = folder / "htdemucs/input/vocals.wav"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"cached vocals")
    save_json(folder / "complete.json", dict(audio_sha256=sha256(target)))
    assert (
        separation.separate(audio, cfg, lambda event: None, cache_only=True) == target
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://example.test:abc/v1",
        "https://example.test:99999/v1",
        "https://example.test/\npath",
    ],
)
def test_bad_url_rejected_before_io(url):
    with pytest.raises(ValueError):
        EngineConfig(llm_base_url=url)
