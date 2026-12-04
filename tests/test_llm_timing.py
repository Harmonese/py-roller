"""Line recovery and optional CTC timing are independent decisions."""

import json

import numpy as np
import pytest

from pyroller.config import EngineConfig
from pyroller.hybrid.anchors import refine_proposals
from pyroller.hybrid.config import AlignmentSettings
from pyroller.hybrid.ordered import ordered_lines
from pyroller.backends.codec import Vocabulary
from pyroller.llm.correspondence import parse_response
from pyroller.llm.pipeline import align_llm
from pyroller.llm.prompts import build_request


def proposal(text="a", start=1.8, end=2.4):
    return dict(
        ordered_lines(text)[0],
        start=start,
        end=end,
        coarse_start=start,
        timing_method="llm_coarse",
        timing_status="coarse_unverified",
        anchors=[],
    )


def blank_evidence(frames=100):
    x = np.full((frames, 3), 0.001, dtype=np.float32)
    x[:, 0] = 0.998
    return x


def test_ctc_can_refine_without_optional_word_anchors():
    v = Vocabulary({"<pad>": 0, "A": 1, "B": 2}, 0)
    x = blank_evidence()
    x[20:24] = [0.001, 0.998, 0.001]
    coarse = proposal()
    rows, _ = refine_proposals([coarse], np.log(x), v, 0, 0.1, 10, AlignmentSettings())
    assert rows[0]["start"] == 2 and rows[0]["timing_method"] == "anchored_ctc"
    assert coarse["start"] == 1.8 and coarse["timing_method"] == "llm_coarse"


def test_weak_ctc_retains_line_and_onset():
    v = Vocabulary({"<pad>": 0, "A": 1, "B": 2}, 0)
    rows, _ = refine_proposals(
        [proposal()], np.log(blank_evidence()), v, 0, 0.1, 10, AlignmentSettings()
    )
    assert len(rows) == 1 and rows[0]["start"] == 1.8
    assert rows[0]["timing_method"] == "llm_coarse"


def test_unencodable_text_retains_coarse_but_does_not_block_neighbour():
    v = Vocabulary({"<pad>": 0, "A": 1, "B": 2}, 0)
    x = blank_evidence()
    x[40:44] = [0.001, 0.998, 0.001]
    rows, reports = refine_proposals(
        [proposal("你好"), proposal(start=3.8, end=4.4)],
        np.log(x),
        v,
        0,
        0.1,
        10,
        AlignmentSettings(),
    )
    assert len(rows) == 2 and rows[0]["timing_reason"] == "unencodable"
    assert rows[1]["start"] == 4 and rows[1]["timing_method"] == "anchored_ctc"
    assert any(r["reason"] == "unencodable" for r in reports if "reason" in r)


def test_long_region_and_no_legal_path_retain_coarse(monkeypatch):
    from pyroller.hybrid import anchors

    v = Vocabulary({"<pad>": 0, "A": 1, "B": 2}, 0)
    rows, reports = refine_proposals(
        [proposal(end=50)],
        np.log(blank_evidence(600)),
        v,
        0,
        0.1,
        60,
        AlignmentSettings(),
    )
    assert rows[0]["start"] == 1.8 and reports[0]["status"] == "coarse_fallback"
    monkeypatch.setattr(
        anchors,
        "forced_path",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no legal path")),
    )
    rows, reports = refine_proposals(
        [proposal()], np.log(blank_evidence()), v, 0, 0.1, 10, AlignmentSettings()
    )
    assert rows[0]["start"] == 1.8 and reports[0]["reason"] == "no legal path"


def test_ctc_cannot_relocate_a_line_to_a_distant_strong_match():
    v = Vocabulary({"<pad>": 0, "A": 1, "B": 2}, 0)
    x = blank_evidence()
    x[60:65] = [0.001, 0.998, 0.001]
    rows, _ = refine_proposals(
        [proposal()], np.log(x), v, 0, 0.1, 10, AlignmentSettings()
    )
    assert rows[0]["start"] == 1.8


def test_neighbouring_instances_stay_ordered_even_if_ctc_is_strong():
    v = Vocabulary({"<pad>": 0, "A": 1, "B": 2}, 0)
    x = blank_evidence()
    x[19:21] = [0.001, 0.998, 0.001]
    x[21:23] = [0.001, 0.001, 0.998]
    coarse = [proposal(start=1.8, end=2.0), proposal("b", start=2.1, end=2.4)]
    rows, _ = refine_proposals(coarse, np.log(x), v, 0, 0.1, 10, AlignmentSettings())
    assert len(rows) == 2 and rows[0]["start"] <= rows[1]["start"]
    assert rows[0]["end"] <= rows[1]["start"]


@pytest.mark.parametrize("start", [True, float("nan"), -1, 11])
def test_invalid_coarse_onset_rejected(start):
    with pytest.raises(ValueError):
        parse_response(
            dict(
                instances=[
                    dict(
                        line=0,
                        status="matched",
                        source="mixed",
                        start=start,
                        first=0,
                        last=0,
                    )
                ]
            ),
            ordered_lines("a"),
            [dict(start_frame=1, end_frame=2)],
            "ordered",
            0,
            0.1,
            10,
        )


@pytest.mark.parametrize("mode", ["ordered", "unordered"])
def test_context_only_stays_diagnostic_while_weak_acoustic_line_survives(
    tmp_path, monkeypatch, mode
):
    from pyroller.llm import pipeline

    v = Vocabulary({"<pad>": 0, "A": 1, "B": 2}, 0)
    x = blank_evidence()
    x[20:22] = [0.001, 0.001, 0.998]

    def complete(config, request, folder, validate, *, on_progress=None):
        return validate(
            dict(
                instances=[
                    dict(
                        line=0,
                        status="ambiguous",
                        source="mixed",
                        start=1.8,
                        first=0,
                        last=0,
                    ),
                    dict(
                        line=1,
                        status="ambiguous",
                        source="context",
                        start=4.0,
                        first=None,
                        last=None,
                    ),
                ]
            )
        ), {}

    monkeypatch.setattr(pipeline, "complete", complete)
    result = align_llm(
        "a\nb",
        np.log(x),
        v,
        0,
        0.1,
        10,
        EngineConfig(alignment_mode=mode),
        tmp_path,
        lambda e: None,
    )
    assert len(result["occurrences"]) == 1 and result["occurrences"][0]["start"] == 1.8
    assert result["occurrences"][0]["timing_method"] == "llm_coarse"
    assert len(result["inferred_occurrences"]) == 1
    assert result["unaligned_lines"][0]["reason"] == "llm_context_only"


def test_tested_prompt_and_modes_are_used_in_api_request():
    ordered = build_request(dict(mode="ordered"), "user-model")
    unordered = build_request(dict(mode="unordered"), "user-model")
    assert ordered["model"] == "user-model"
    assert "尽可能完整" in ordered["messages"][0]["content"]
    assert ordered["messages"][0] != unordered["messages"][0]
    assert json.loads(ordered["messages"][1]["content"]) == dict(mode="ordered")
