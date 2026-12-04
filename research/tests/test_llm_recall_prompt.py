import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/scripts"))
spec = importlib.util.spec_from_file_location(
    "recall", ROOT / "research/scripts/llm_recall_prompt.py"
)
recall = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recall)


def inputs():
    return dict(
        lyrics=[dict(text="a", units=[["a", "A"]])],
        duration=10.0,
        origin=0.0125,
        step=0.02,
    ), [dict(start_frame=100, end_frame=101)]


def test_mixed_fragment_keeps_rough_onset_without_word_anchors():
    p, e = inputs()
    result = recall.validate(
        dict(
            instances=[
                dict(
                    line=0,
                    status="ambiguous",
                    source="mixed",
                    start=1.0,
                    first=0,
                    last=0,
                )
            ]
        ),
        p,
        e,
        "ordered",
    )
    assert result["occurrences"][0]["start"] == 1.0
    assert result["occurrences"][0]["observed_start"] > 2.0


def test_context_only_is_separate_from_evidence():
    p, e = inputs()
    result = recall.validate(
        dict(
            instances=[
                dict(
                    line=0,
                    status="ambiguous",
                    source="context",
                    start=1.0,
                    first=None,
                    last=None,
                )
            ]
        ),
        p,
        e,
        "ordered",
    )
    assert result["occurrences"][0]["source"] == "context"
    with pytest.raises(ValueError):
        recall.validate(
            dict(
                instances=[
                    dict(
                        line=0,
                        status="ambiguous",
                        source="context",
                        start=1.0,
                        first=0,
                        last=0,
                    )
                ]
            ),
            p,
            e,
            "ordered",
        )


def test_unlocated_has_no_required_evidence_source():
    p, e = inputs()
    result = recall.validate(
        dict(
            instances=[
                dict(
                    line=0,
                    status="unlocated",
                    source=None,
                    start=None,
                    first=None,
                    last=None,
                )
            ]
        ),
        p,
        e,
        "ordered",
    )
    assert len(result["unlocated"]) == 1 and not result["occurrences"]


def test_unordered_repeats_allowed_and_ordered_requires_every_instance():
    p, e = inputs()
    row = dict(line=0, status="matched", source="acoustic", start=2.0, first=0, last=0)
    result = recall.validate(
        dict(instances=[row, dict(row, start=5.0)]), p, e, "unordered"
    )
    assert len(result["occurrences"]) == 2
    with pytest.raises(ValueError):
        recall.validate(dict(instances=[]), p, e, "ordered")


def test_direct_proxy_override_is_process_local(tmp_path, monkeypatch):
    monkeypatch.setattr(recall.os, "environ", dict(recall.os.environ))
    monkeypatch.setenv("https_proxy", "http://localhost:9910")
    monkeypatch.setattr(recall, "OUT", tmp_path)
    installed = []
    monkeypatch.setattr(recall.urllib.request, "install_opener", installed.append)
    recall.direct_requests()
    import os

    assert "https_proxy" not in os.environ and os.environ["NO_PROXY"] == "*"
    assert installed
