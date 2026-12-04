"""Validate model identifiers and normalize line correspondences, without scoring."""

from dataclasses import dataclass
import math


@dataclass
class Correspondences:
    located: list[dict]
    unlocated: list[dict]
    issues: list[dict]


def evidence_span(first, last, records, origin, step, duration):
    if (
        type(first) is not int
        or type(last) is not int
        or not 0 <= first <= last < len(records)
    ):
        raise ValueError("Invalid LLM evidence IDs")
    return (
        min(duration, origin + records[first]["start_frame"] * step),
        min(duration, origin + records[last]["end_frame"] * step),
    )


def word_anchors(items, words, records, origin, step, duration):
    if items is None:
        return []
    if not isinstance(items, list) or len(items) > 16:
        raise ValueError("Invalid optional LLM word anchors")
    anchors = []
    previous_unit = previous_end = -1
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("LLM anchor must be an object")
        unit = item.get("unit")
        first = item.get("first")
        last = item.get("last")
        start, end = evidence_span(first, last, records, origin, step, duration)
        if (
            type(unit) is not int
            or not 0 <= unit < len(words)
            or unit <= previous_unit
            or first <= previous_end
        ):
            raise ValueError("Invalid LLM word anchor unit/order")
        anchors.append(dict(unit=unit, first=first, last=last, start=start, end=end))
        previous_unit, previous_end = unit, last
    return anchors


def parse_response(prediction, lines, records, mode, origin, step, duration):
    if not isinstance(prediction, dict) or not isinstance(
        prediction.get("instances"), list
    ):
        raise ValueError("LLM instances must be a list")
    entries = prediction["instances"]
    if any(not isinstance(row, dict) for row in entries):
        raise ValueError("LLM instances must be objects")
    if len(entries) > max(64, 8 * len(lines)):
        raise ValueError("LLM instance budget exceeded")
    if mode == "ordered" and [row.get("line") for row in entries] != list(
        range(len(lines))
    ):
        raise ValueError(
            "Ordered response must contain each input instance exactly once in order"
        )
    located = []
    unlocated = []
    issues = []
    previous = -1.0
    used = set()
    for number, item in enumerate(entries):
        li = item.get("line")
        status = item.get("status")
        if (
            type(li) is not int
            or not 0 <= li < len(lines)
            or status not in ("matched", "ambiguous", "unlocated")
        ):
            raise ValueError("Invalid LLM lyric identity/status")
        line = lines[li]
        row = dict(
            line,
            model_instance_index=number,
            occurrence_id=line.get("occurrence_id", f"occ-{number + 1:06d}"),
            llm_status=status,
            llm_reason=str(item.get("reason", "")),
        )
        start = item.get("start")
        first = item.get("first")
        last = item.get("last")
        if status == "unlocated":
            if any(v is not None for v in (start, first, last)):
                raise ValueError("Unlocated instance has a position")
            unlocated.append(dict(row, reason="llm_unlocated"))
            continue
        source = item.get("source")
        if source not in ("acoustic", "mixed", "context"):
            raise ValueError("Invalid LLM correspondence source")
        if (
            type(start) not in (int, float)
            or not math.isfinite(start)
            or not 0 <= start <= duration
        ):
            raise ValueError("Invalid LLM coarse onset")
        if source == "context":
            if first is not None or last is not None:
                raise ValueError("Context-only correspondence claims acoustic evidence")
            observed_start = observed_end = None
            end = start
        else:
            observed_start, observed_end = evidence_span(
                first, last, records, origin, step, duration
            )
            end = max(start, observed_end)
            if (first, last) in used:
                issues.append(dict(instance=number, reason="reused_evidence_span"))
            used.add((first, last))
        if start < previous:
            issues.append(dict(instance=number, reason="onset_order_regression"))
        previous = start
        row.update(
            start=float(start),
            end=float(end),
            coarse_start=float(start),
            coarse_end=float(end),
            observed_start=observed_start,
            observed_end=observed_end,
            evidence_first=first,
            evidence_last=last,
            correspondence_source=source,
            anchors=word_anchors(
                item.get("anchors"), line["words"], records, origin, step, duration
            ),
            content_status="llm_" + status + "_unverified",
            timing_status="coarse_unverified",
            timing_method="llm_coarse",
            status="needs_review",
            finalized=True,
            end_status="coarse",
            character_path=None,
        )
        located.append(row)
    return Correspondences(located, unlocated, issues)
