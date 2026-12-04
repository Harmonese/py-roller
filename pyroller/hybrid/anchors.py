"""Bounded CTC timing of already located proposals; failure retains coarse data.

This module owns no discovery, LLM prompt, HTTP request, or lyric identity policy.
"""

from dataclasses import dataclass
from .alignment import encode, frame_slice, word_evidence
from ._alignment import forced_path


@dataclass(frozen=True)
class ProposalTimingSettings:
    """Fixed refinement budget, independent of Whisper search experiments."""

    max_word_gap_seconds: float = 6.0
    group_seconds: float = 32.0
    padding_seconds: float = 2.0
    anchor_tolerance: float = 0.5
    unknown_cost: float = 6.0


def onset_interval(rows, index, tolerance, duration):
    start = rows[index]["start"]
    left = max(0.0, start - tolerance)
    right = min(duration, start + tolerance)
    # Midpoints separate neighbouring coarse instances without dropping either.
    if index:
        left = max(left, (rows[index - 1]["start"] + start) / 2)
    if index + 1 < len(rows):
        right = min(right, (start + rows[index + 1]["start"]) / 2)
    return left, right


def refine_proposals(coarse, logp, vocabulary, origin, step, duration, settings):
    rows = [dict(r) for r in coarse]
    encodings = {}
    reports = []
    groups = []
    for i, row in enumerate(rows):
        try:
            encodings[i] = encode(row["text"], vocabulary)
        except ValueError as exc:
            row["timing_reason"] = "unencodable"
            reports.append(
                dict(
                    indices=[i],
                    status="coarse_fallback",
                    reason="unencodable",
                    detail=str(exc),
                )
            )
    for i, row in enumerate(coarse):
        if i not in encodings:
            continue
        if (
            groups
            and groups[-1][-1] == i - 1
            and row["start"] - coarse[i - 1]["end"] <= settings.max_word_gap_seconds
            and row["end"]
            - coarse[groups[-1][0]]["start"]
            + 2 * settings.padding_seconds
            <= settings.group_seconds
        ):
            groups[-1].append(i)
        else:
            groups.append([i])
    for group in groups:
        first, last = group[0], group[-1]
        left = max(0.0, coarse[first]["start"] - settings.padding_seconds)
        right = min(duration, coarse[last]["end"] + settings.padding_seconds)
        if first:
            left = max(left, coarse[first - 1]["end"])
        if last + 1 < len(coarse):
            right = min(right, coarse[last + 1]["start"])
        record = dict(indices=group, start=left, end=right)
        try:
            if right <= left or right - left > settings.group_seconds:
                raise ValueError("region budget or conflicting coarse boundaries")
            a, b = frame_slice(left, right, origin, step, len(logp))
            block = logp[a:b]
            labels = []
            bounds = {}
            offsets = []
            for i in group:
                encoded, spans = encodings[i]
                offset = len(labels)
                labels.extend(encoded)
                mapped = [(offset + x, offset + y) for x, y in spans]
                offsets.append((i, offset, len(labels), mapped))
                low, high = onset_interval(
                    coarse, i, settings.anchor_tolerance, duration
                )
                low, high = frame_slice(low, high, origin, step, len(logp))
                bounds[offset] = [max(0, low - a), min(len(block), high - a)]
                for anchor in coarse[i].get("anchors", []):
                    low, high = frame_slice(
                        anchor["start"] - settings.anchor_tolerance,
                        anchor["end"] + settings.anchor_tolerance,
                        origin,
                        step,
                        len(logp),
                    )
                    label = mapped[anchor["unit"]][0]
                    old_low, old_high = bounds.get(label, (0, len(block)))
                    bounds[label] = [
                        max(old_low, low - a, 0),
                        min(old_high, high - a, len(block)),
                    ]
                if any(high <= low for low, high in bounds.values()):
                    raise ValueError("conflicting timing constraints")
            path = forced_path(
                block,
                labels,
                vocabulary["<pad>"],
                settings.unknown_cost,
                onset_bounds=bounds,
            )
            for i, start, end, spans in offsets:
                row = rows[i]
                words = word_evidence(path, labels, spans, block, a, origin, step)
                supported = sum(w["character_support"] >= 0.5 for w in words)
                checks = dict(
                    initial_unit_supported=words[0]["character_support"] >= 0.5,
                    supported_units=supported,
                    required_supported_units=max(1, (len(words) + 1) // 2),
                    anchor_units_supported=all(
                        words[x["unit"]]["character_support"] >= 0.5
                        for x in row.get("anchors", [])
                    ),
                )
                row.update(word_evidence=words, ctc_checks=checks)
                if (
                    checks["initial_unit_supported"]
                    and supported >= checks["required_supported_units"]
                    and checks["anchor_units_supported"]
                ):
                    row.update(
                        start=words[0]["start"],
                        end=words[-1]["end"],
                        timing_method="anchored_ctc",
                        timing_status="ctc_supported_unverified",
                        end_status="ctc_unverified",
                        character_path=dict(
                            tokens=labels[start:end],
                            starts=[a + x for x in path["starts"][start:end]],
                            ends=[a + x for x in path["ends"][start:end]],
                        ),
                    )
                else:
                    row["timing_reason"] = "weak_ctc_support"
            record.update(
                status="path_computed",
                refined_indices=[
                    i for i in group if rows[i]["timing_method"] == "anchored_ctc"
                ],
            )
        except (ValueError, RuntimeError) as exc:
            record.update(status="coarse_fallback", reason=str(exc))
            for i in group:
                rows[i]["timing_reason"] = str(exc)
        reports.append(record)
    for i, row in enumerate(rows):
        row["acoustic_end"] = row["end"]
        row["end"] = max(
            row["start"],
            min(row["end"], rows[i + 1]["start"] if i + 1 < len(rows) else duration),
        )
    return rows, reports
