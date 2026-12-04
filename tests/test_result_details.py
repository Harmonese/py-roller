import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from pyroller import runtime
from pyroller.backends import llm
from pyroller.config import EngineConfig
from pyroller.lyrics import lyric_inventory, ordered_lines
from pyroller.protocol import alignment_document
from test_runtime import fake_runtime as _fake_runtime_fixture

fake_runtime = _fake_runtime_fixture


def located(line, index, method="llm_coarse", source="acoustic"):
    return dict(
        line,
        occurrence_id=line.get("occurrence_id", f"occ-{index}"),
        start=index + 0.5,
        end=index + 1.0,
        timing_method=method,
        timing_status="unverified",
        correspondence_source=source,
        finalized=True,
        status="needs_review",
        internal_secret="excluded",
    )


def test_ordered_counts_instances_and_distinct_missing_text_separately():
    lines = ordered_lines("a\na\nb\nc\nd")
    inferred = located(lines[3], 3, source="context")
    missing = [
        dict(lines[i], reason="llm_context_only" if i == 3 else "llm_unlocated")
        for i in (1, 3, 4)
    ]
    result = dict(
        inventory=lines,
        reference_order_used=True,
        occurrences=[located(lines[0], 0), located(lines[2], 2, "anchored_ctc")],
        unaligned_lines=missing,
        inferred_occurrences=[inferred],
    )
    public = alignment_document(result, "test", 10)
    assert public["summary"] == dict(
        lines=2,
        duration=10,
        input_lines=5,
        located_instances=2,
        coarse_instances=1,
        refined_instances=1,
        other_timing_instances=0,
        unlocated_input_lines=3,
        unobserved_lines=2,
        inferred_instances=1,
    )
    assert [r["text"] for r in public["unobserved_lines"]] == ["c", "d"]
    assert len(public["unaligned_lines"]) == 3
    assert public["inferred_occurrences"][0]["text"] == "c"
    assert "internal_secret" not in json.dumps(public)
    assert "words" not in public["unaligned_lines"][0]


def test_unordered_counts_inventory_identities_without_guessing_missing_repeats():
    inventory = lyric_inventory("a\nb\nc\na")
    result = dict(
        inventory=inventory,
        reference_order_used=False,
        occurrences=[
            located(inventory[0], 0),
            located(inventory[0], 2, "anchored_ctc"),
        ],
        unaligned_lines=[dict(inventory[1], reason="llm_unlocated")],
        inferred_occurrences=[located(inventory[2], 4, source="context")],
    )
    public = alignment_document(result, "test", 10)
    assert public["alignment_mode"] == "unordered"
    assert (
        "unaligned_lines" not in public
    )  # There is no known set of performance instances.
    assert [r["text"] for r in public["unobserved_lines"]] == ["b", "c"]
    assert public["summary"]["input_lines"] == 3
    assert public["summary"]["located_instances"] == 2
    assert public["summary"]["unlocated_input_lines"] == 2
    assert public["summary"]["inferred_instances"] == 1


def test_unknown_timing_method_is_not_assumed_refined():
    line = lyric_inventory("a")[0]
    public = alignment_document(
        dict(inventory=[line], occurrences=[located(line, 0, "future_method")]),
        "test",
        10,
    )
    assert (
        public["summary"]["coarse_instances"]
        == public["summary"]["refined_instances"]
        == 0
    )
    assert public["summary"]["other_timing_instances"] == 1


@pytest.mark.parametrize("backend", ["whisper", "llm"])
@pytest.mark.parametrize("mode", ["ordered", "unordered"])
def test_runtime_summary_matches_final_snapshot_and_completed(
    fake_runtime, tmp_path, monkeypatch, backend, mode
):
    audio, lyrics = fake_runtime
    if backend == "llm":
        lyrics.write_text("a\nb\nc")
        monkeypatch.setenv("PYROLLER_TEST_RESULT_KEY", "test-key")

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self, *args):
                instances = [
                    dict(
                        line=0,
                        status="matched",
                        source="acoustic",
                        start=1.8,
                        first=0,
                        last=0,
                    ),
                    dict(
                        line=1,
                        status="ambiguous",
                        source="context",
                        start=5.0,
                        first=None,
                        last=None,
                    ),
                    dict(line=2, status="unlocated", start=None, first=None, last=None),
                ]
                return json.dumps(
                    dict(
                        choices=[
                            dict(
                                finish_reason="stop",
                                message=dict(
                                    content=json.dumps(dict(instances=instances))
                                ),
                            )
                        ]
                    )
                ).encode()

        monkeypatch.setattr(llm, "open_request", lambda *args, **kwargs: Response())
    cfg = EngineConfig(
        alignment_backend=backend,
        alignment_mode=mode,
        cache_dir=tmp_path / "cache",
        llm_base_url="https://provider.test/v1",
        llm_model="test",
        llm_api_key_env="PYROLLER_TEST_RESULT_KEY",
    )
    events = []
    output = tmp_path / "out"
    document = runtime.align(audio, lyrics, output, cfg, on_event=events.append)
    final = [e for e in events if e["type"] == "snapshot"][-1]
    for key in (
        "summary",
        "unobserved_lines",
        "inferred_occurrences",
        "alignment_mode",
    ):
        assert final[key] == document[key]
    assert events[-1]["summary"] == document["summary"]
    assert json.loads((output / "alignment.json").read_text()) == document
    if backend == "llm":
        assert document["summary"]["located_instances"] == 1
        assert document["summary"]["inferred_instances"] == 1
        assert document["summary"]["unlocated_input_lines"] == 2
        assert document["inferred_occurrences"][0]["text"] == "b"
        assert len((output / "result.lrc").read_text().splitlines()) == 1
    root = Path(__file__).resolve().parents[1] / "docs/protocol-v2"
    schemas = {p.name: json.loads(p.read_text()) for p in root.glob("*.schema.json")}
    registry = Registry().with_resources(
        (name, Resource.from_contents(schema)) for name, schema in schemas.items()
    )
    Draft202012Validator(schemas["alignment.schema.json"], registry=registry).validate(
        document
    )
    validator = Draft202012Validator(schemas["event.schema.json"], registry=registry)
    for event in events:
        validator.validate(event)
