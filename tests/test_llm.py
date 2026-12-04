import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pyroller.config import EngineConfig
from pyroller.backends import llm
from pyroller.backends.codec import Vocabulary
from pyroller.backends.llm_evidence import evidence_table
from pyroller.llm.correspondence import parse_response
from pyroller.llm.prompts import MODE_PROMPTS as MODES
from pyroller.hybrid.ordered import ordered_lines
from pyroller.hybrid.matching import lyric_inventory
from pyroller.hybrid.anchors import refine_proposals
from pyroller.hybrid.config import AlignmentSettings
from test_runtime import fake_runtime as _fake_runtime_fixture

fake_runtime = _fake_runtime_fixture


def test_backend_env_cli_and_protocol(tmp_path, monkeypatch):
    from pyroller.cli import parser, llm_options
    from pyroller.protocol import load_request

    monkeypatch.setenv("PYROLLER_ALIGNMENT_BACKEND", "llm")
    monkeypatch.setenv("PYROLLER_LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("PYROLLER_LLM_MODEL", "test")
    assert EngineConfig().alignment_backend == "llm"
    args = parser().parse_args(
        ["align", "a", "b", "-o", "c", "--alignment-backend", "whisper"]
    )
    assert EngineConfig(**llm_options(args)).alignment_backend == "whisper"
    p = tmp_path / "r.json"
    p.write_text(
        json.dumps(
            dict(
                protocol_version=2,
                request_id="x",
                audio="a",
                lyrics="b",
                output="c",
                options=dict(alignment_backend="llm", llm_api_key_file="secret.txt"),
            )
        )
    )
    assert load_request(p).config.llm_api_key_file == tmp_path / "secret.txt"
    for url in (
        "https://u:password@example.test/v1",
        "https://example.test?key=secret",
        "file:///tmp/a",
    ):
        with pytest.raises(ValueError):
            EngineConfig(llm_base_url=url)
    with pytest.raises(ValueError):
        EngineConfig(alignment_backend="ctc-llm")


def test_ctc_collapse_and_complete_vocabulary():
    v = Vocabulary({"<pad>": 0, "A": 1}, 0)
    x = np.log(
        np.array([[0.1, 0.9], [0.1, 0.9], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
    )
    rows, table = evidence_table(x, v)
    assert [(r["start_frame"], r["end_frame"]) for r in rows] == [(0, 2), (3, 4)]
    assert "0|0|2|A" in table
    with pytest.raises(ValueError):
        evidence_table(np.c_[x, np.zeros(4)], v)


def test_chinese_llm_keeps_full_vocabulary_and_separate_cache(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from pyroller.backends.ctc import CTCStream

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="test"))
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(__version__="test")
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            dict(pad_token_id=0, vocab_size=3, conv_kernel=[10], conv_stride=[5])
        )
    )
    (model / "vocab.json").write_text(json.dumps({"<pad>": 0, "我": 1, "你": 2}))
    (model / "pytorch_model.bin").write_bytes(b"not loaded")
    config = EngineConfig(language="zh", ctc_device="cpu", cache_dir=tmp_path / "cache")
    whisper = CTCStream(np.zeros(100), "audio", model, config, "我")
    llm_stream = CTCStream(
        np.zeros(100), "audio", model, replace(config, alignment_backend="llm"), "我"
    )
    assert whisper.projection is not None and llm_stream.projection is None
    assert "你" not in whisper.vocabulary and "你" in llm_stream.vocabulary
    assert whisper.cache != llm_stream.cache


def validate(*args):
    result = parse_response(*args)
    return result.located, result.unlocated


def entry(
    line, unit=None, first=0, last=0, status="matched", start=None, source="acoustic"
):
    item = dict(
        line=line,
        status=status,
        source=source,
        start=first * 0.2 if start is None else start,
        first=first,
        last=last,
    )
    if status == "unlocated":
        item.update(start=None, first=None, last=None)
    elif source == "context":
        item.update(first=None, last=None)
    if unit is not None:
        item["anchors"] = [dict(unit=unit, first=first, last=last)]
    return item


def test_ordered_and_unordered_instances_are_different():
    ordered = ordered_lines("a\na")
    inventory = lyric_inventory("a\na")
    records = [dict(start_frame=i * 10, end_frame=i * 10 + 1) for i in range(3)]
    pred = dict(instances=[entry(0), entry(0, first=2, last=2)])
    rows, _ = validate(pred, inventory, records, "unordered", 0, 0.02, 1)
    assert len(rows) == 2 and rows[0]["line_id"] == rows[1]["line_id"]
    assert rows[0]["occurrence_id"] != rows[1]["occurrence_id"]
    with pytest.raises(ValueError):
        validate(pred, ordered, records, "ordered", 0, 0.02, 1)
    pred = dict(instances=[entry(0), entry(1, status="unlocated")])
    rows, missing = validate(pred, ordered, records, "ordered", 0, 0.02, 1)
    assert len(rows) == len(missing) == 1 and missing[0]["input_line_index"] == 1
    assert MODES["ordered"] != MODES["unordered"]


@pytest.mark.parametrize(
    "anchor",
    [
        dict(unit=True, first=0, last=0),
        dict(unit=9, first=0, last=0),
        dict(unit=0, first=0, last=8),
    ],
)
def test_invalid_model_anchors_rejected(anchor):
    item = entry(0)
    item["anchors"] = [anchor]
    with pytest.raises(ValueError):
        validate(
            dict(instances=[item]),
            ordered_lines("a"),
            [dict(start_frame=1, end_frame=2)],
            "ordered",
            0,
            0.02,
            1,
        )


def test_audio_reuse_is_diagnosed_without_losing_coarse_correspondence():
    result = parse_response(
        dict(instances=[entry(0), entry(0, start=0.5)]),
        lyric_inventory("a"),
        [dict(start_frame=1, end_frame=2)],
        "unordered",
        0,
        0.02,
        1,
    )
    assert len(result.located) == 2
    assert result.issues == [dict(instance=1, reason="reused_evidence_span")]


def test_empty_unordered_result_preserves_unobserved_inventory():
    inventory = lyric_inventory("one\ntwo")
    assert validate({"instances": []}, inventory, [], "unordered", 0, 0.02, 1) == (
        [],
        [],
    )
    with pytest.raises(ValueError):
        validate({"instances": []}, ordered_lines("one"), [], "ordered", 0, 0.02, 1)


def test_http_failure_is_reported_without_caching_or_exposing_key(
    tmp_path, monkeypatch
):
    import io
    import urllib.error

    key = "a-secret-test-key"
    monkeypatch.setenv("PYROLLER_LLM_API_KEY", key)
    cfg = EngineConfig(
        alignment_backend="llm",
        cache_dir=tmp_path / "cache",
        llm_base_url="https://example.test/v1",
        llm_model="test",
    )

    def fail(*args, **kwargs):
        raise urllib.error.HTTPError(
            "https://example.test",
            429,
            "limit",
            {},
            io.BytesIO(("failed " + key).encode()),
        )

    monkeypatch.setattr(llm, "open_request", fail)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        llm.complete(cfg, {}, tmp_path / "out", lambda p: p)
    assert "[REDACTED]" in (tmp_path / "out/error.json").read_text()
    assert key not in (tmp_path / "out/error.json").read_text()
    assert not list((tmp_path / "cache").rglob("response.json"))


def test_models_all_uses_selected_backend(tmp_path, monkeypatch, capsys):
    from pyroller import cli, doctor
    from pyroller.backends import catalog

    seen = []
    monkeypatch.setattr(catalog, "resolve_model", lambda kind, cfg: seen.append(kind))
    monkeypatch.setattr(doctor, "model_inventory", lambda cfg: [])
    assert cli.main(["models", "download", "--alignment-backend", "llm", "--json"]) == 0
    assert seen == ["ctc"]
    json.loads(capsys.readouterr().out)


def test_midline_proposal_is_kept_when_ctc_cannot_recover_prefix():
    v = Vocabulary({"<pad>": 0, "A": 1, "B": 2}, 0)
    x = np.full((100, 3), 0.001, dtype=np.float32)
    x[:, 0] = 0.998
    x[50] = [0.001, 0.001, 0.998]
    coarse = dict(
        ordered_lines("a b")[0],
        start=0.5,
        end=1.02,
        anchors=[dict(unit=1, start=1.0, end=1.02)],
        timing_method="llm_coarse",
        timing_status="coarse_unverified",
    )
    rows, reports = refine_proposals(
        [coarse], np.log(x), v, 0, 0.02, 2, AlignmentSettings()
    )
    assert len(rows) == 1 and rows[0]["start"] == 0.5
    assert rows[0]["timing_method"] == "llm_coarse"
    assert coarse["start"] == 0.5
    assert reports


def test_http_cache_offline_and_credentials_never_persisted(tmp_path, monkeypatch):
    secret = "secret-test-key"
    monkeypatch.setenv("PYROLLER_LLM_API_KEY", secret)
    cfg = EngineConfig(
        alignment_backend="llm",
        cache_dir=tmp_path / "cache",
        llm_base_url="https://example.test/v1",
        llm_model="test",
    )
    raw = dict(
        model="test",
        usage=dict(prompt_tokens=10),
        choices=[dict(finish_reason="stop", message=dict(content='{"instances":[]}'))],
    )
    calls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self, *a):
            return json.dumps(raw).encode()

    def transport(req, **kwargs):
        calls.append(req)
        assert req.get_header("Authorization") == "Bearer " + secret
        return Response()

    monkeypatch.setattr(llm, "open_request", transport)
    request = dict(model="test", messages=[])
    first, m = llm.complete(cfg, request, tmp_path / "one", lambda p: p)
    monkeypatch.delenv("PYROLLER_LLM_API_KEY")
    again, m2 = llm.complete(
        replace(cfg, offline=True), request, tmp_path / "two", lambda p: p
    )
    assert first == again and len(calls) == 1 and m2["llm_cache_hits"] == 1
    for p in tmp_path.rglob("*.json"):
        assert secret not in p.read_text()
    with pytest.raises(FileNotFoundError):
        llm.complete(
            replace(cfg, offline=True),
            dict(model="test2"),
            tmp_path / "three",
            lambda p: p,
        )


def test_rejected_completion_does_not_poison_cache(tmp_path, monkeypatch):
    cfg = EngineConfig(
        alignment_backend="llm",
        cache_dir=tmp_path / "cache",
        llm_base_url="http://local",
        llm_model="x",
    )
    monkeypatch.setattr(llm, "key_for", lambda c: "test")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self, *a):
            return json.dumps(
                dict(choices=[dict(finish_reason="length", message=dict(content="{}"))])
            ).encode()

    monkeypatch.setattr(llm, "open_request", lambda *a, **k: Response())
    with pytest.raises(ValueError):
        llm.complete(cfg, {}, tmp_path / "out", lambda p: p)
    assert not list((tmp_path / "cache").rglob("response.json"))


def test_runtime_llm_does_not_resolve_whisper(fake_runtime, tmp_path, monkeypatch):
    from pyroller import runtime
    from pyroller.llm import pipeline

    monkeypatch.setenv("PYROLLER_LLM_API_KEY", "test-key")
    seen = []
    monkeypatch.setattr(
        runtime, "resolve_model", lambda kind, c: seen.append(kind) or tmp_path
    )
    monkeypatch.setattr(
        runtime,
        "WhisperStream",
        lambda *a: (_ for _ in ()).throw(AssertionError("Whisper loaded")),
    )

    def fake(*args):
        assert args[6].alignment_backend == "llm"
        return dict(
            occurrences=[],
            coarse_occurrences=[],
            unaligned_lines=[],
            reference_order_used=True,
            metrics={},
        )

    monkeypatch.setattr(pipeline, "align_llm", fake)
    doc = runtime.align(
        *fake_runtime,
        tmp_path / "out",
        EngineConfig(
            alignment_backend="llm", llm_base_url="http://local", llm_model="x"
        ),
    )
    assert seen == ["ctc"] and doc["alignment_backend"] == "llm"
    events = [
        json.loads(s) for s in (tmp_path / "out/events.jsonl").read_text().splitlines()
    ]
    assert (
        events[-1]["type"] == "completed"
        and sum(e["type"] == "snapshot" for e in events) == 1
    )


@pytest.mark.parametrize("mode", ["ordered", "unordered"])
def test_complete_llm_job_and_offline_replay(fake_runtime, tmp_path, monkeypatch, mode):
    from pyroller import runtime

    monkeypatch.setenv("PYROLLER_LLM_API_KEY", "testing-key")
    monkeypatch.setattr(
        runtime,
        "WhisperStream",
        lambda *a: (_ for _ in ()).throw(AssertionError("Whisper loaded")),
    )

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self, *a):
            return json.dumps(
                dict(
                    model="test",
                    choices=[
                        dict(
                            finish_reason="stop",
                            message=dict(
                                content=json.dumps(
                                    dict(instances=[entry(0, start=1.8)])
                                )
                            ),
                        )
                    ],
                )
            ).encode()

    monkeypatch.setattr(llm, "open_request", lambda *a, **k: Response())
    config = EngineConfig(
        alignment_backend="llm",
        alignment_mode=mode,
        cache_dir=tmp_path / "cache",
        llm_base_url="http://local",
        llm_model="test",
    )
    doc = runtime.align(*fake_runtime, tmp_path / "first", config)
    assert doc["lines"][0]["start"] == pytest.approx(2.0)
    assert doc["lines"][0]["timing_method"] == "anchored_ctc"
    monkeypatch.delenv("PYROLLER_LLM_API_KEY")
    replay = runtime.align(
        *fake_runtime, tmp_path / "replay", replace(config, offline=True)
    )
    assert replay["lines"] == doc["lines"]
    assert (
        json.loads((tmp_path / "replay/result.json").read_text())["metrics"][
            "llm_cache_hits"
        ]
        == 1
    )
    import jsonschema

    root = Path(__file__).resolve().parents[1] / "docs/protocol-v2"
    jsonschema.validate(
        replay, json.loads((root / "alignment.schema.json").read_text())
    )
