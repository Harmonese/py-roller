"""CTC summary -> line correspondence -> optional timing refinement."""

import json
import time

from ..backends.llm import complete
from ..backends.llm_evidence import POLICY, evidence_table, lyric_payload
from ..hybrid.anchors import ProposalTimingSettings, refine_proposals
from ..hybrid.io import save_json
from ..lyrics import lyric_inventory, ordered_lines
from .correspondence import parse_response
from .prompts import PROMPT_VERSION, build_request


def align_llm(text, logp, vocabulary, origin, step, duration, config, output, emit):
    tick = time.perf_counter()
    mode = config.alignment_mode
    lines = ordered_lines(text) if mode == "ordered" else lyric_inventory(text)
    records, table = evidence_table(logp, vocabulary)
    payload = dict(
        version=POLICY,
        mode=mode,
        origin=origin,
        step=step,
        duration=duration,
        lyrics=lyric_payload(lines, vocabulary),
        evidence_table=table,
    )
    size = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    if size > 250000:
        raise ValueError(
            "LLM evidence exceeds 250000-character budget; input was not truncated"
        )
    folder = output / "llm"
    save_json(
        folder / "evidence.json",
        dict(policy=POLICY, records=records, origin=origin, step=step),
    )
    save_json(folder / "input.json", payload)
    emit(dict(type="progress", stage="llm", input_characters=size))
    prepared = time.perf_counter() - tick
    parsed, metrics = complete(
        config,
        build_request(payload, config.llm_model),
        folder,
        lambda p: parse_response(p, lines, records, mode, origin, step, duration),
        on_progress=emit,
    )
    emit(dict(type="progress", stage="alignment"))
    tick = time.perf_counter()
    missing = list(parsed.unlocated)
    inferred = [r for r in parsed.located if r["correspondence_source"] == "context"]
    missing.extend(dict(r, reason="llm_context_only") for r in inferred)
    proposals = [r for r in parsed.located if r["correspondence_source"] != "context"]
    if mode == "unordered":
        proposals.sort(key=lambda r: r["start"])
    coarse = []
    for row in proposals:
        if coarse and row["start"] < coarse[-1]["start"]:
            missing.append(dict(row, reason="timing_order_conflict"))
            continue
        coarse.append(row)
    rows, reports = refine_proposals(
        coarse, logp, vocabulary, origin, step, duration, ProposalTimingSettings()
    )
    unaligned = [
        {
            k: r[k]
            for k in ("occurrence_id", "line_id", "input_line_index", "text", "reason")
            if k in r
        }
        for r in missing
    ]
    if mode == "ordered":
        unaligned.sort(key=lambda r: r["input_line_index"])
    elapsed = time.perf_counter() - tick
    return dict(
        schema_version=1,
        engine="llm_ctc",
        alignment_backend="llm",
        alignment_mode=mode,
        occurrences=rows,
        coarse_occurrences=coarse,
        inferred_occurrences=inferred,
        inventory=lines,
        unaligned_lines=unaligned,
        assignments=parsed.located,
        correspondence_issues=parsed.issues,
        timing_groups=reports,
        prompt_version=PROMPT_VERSION,
        unobserved_line_ids=[
            r["line_id"]
            for r in lines
            if r["line_id"] not in {x["line_id"] for x in rows}
        ],
        reference_used=False,
        reference_order_used=mode == "ordered",
        metrics=dict(
            metrics,
            llm_prepare_seconds=prepared,
            alignment_seconds=elapsed,
            processing_seconds=prepared + elapsed,
            llm_candidate_instances=len(parsed.located),
            llm_context_only_instances=len(inferred),
            llm_coarse_instances=sum(r["timing_method"] == "llm_coarse" for r in rows),
            llm_refined_instances=sum(
                r["timing_method"] == "anchored_ctc" for r in rows
            ),
        ),
    )
