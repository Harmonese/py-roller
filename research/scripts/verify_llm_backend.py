"""Verify frozen v1 artifacts, without importing the current timing algorithm."""

import argparse
from pathlib import Path
import sys

import jsonschema
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pyroller.hybrid.io import read_json, save_json, sha256
from pyroller.protocol import public_lines


def main(key_file=None):
    out = ROOT / "py-roller-artifacts/llm-backend-v1"
    schemas = ROOT / "docs/protocol-v2"
    alignment = read_json(schemas / "alignment.schema.json")
    event = read_json(schemas / "event.schema.json")
    # Give the relative line-schema references a local registry, never a URL fetch.
    event["$id"] = (schemas / "event.schema.json").as_uri()
    registry = Registry().with_resource(
        (schemas / "alignment.schema.json").as_uri(), Resource.from_contents(alignment)
    )
    validator = jsonschema.Draft202012Validator(event, registry=registry)
    checks = []
    for sid in ("M01", "M02", "M03"):
        for mode in ("ordered", "unordered"):
            folder = out / sid / mode / "llm"
            run = read_json(folder / "run.json")
            events = [
                __import__("json").loads(s)
                for s in (folder / "events.jsonl").read_text().splitlines()
            ]
            assert (folder / "events.jsonl").read_text() == (
                folder.parent / "llm.stdout.jsonl"
            ).read_text()
            for row in events:
                validator.validate(row)
            assert [e["sequence"] for e in events] == list(range(1, len(events) + 1))
            assert (
                sum(e["type"] in ("completed", "failed", "cancelled") for e in events)
                == 1
            )
            assert not any(e.get("stage") == "whisper" for e in events)
            record = dict(song=sid, mode=mode, status=run["status"], events=len(events))
            if run["status"] == "complete":
                document = read_json(folder / "alignment.json")
                jsonschema.validate(document, alignment)
                assert run["whisper_model"] is None and run["whisper_cache"] is None
                result = read_json(folder / "result.json")
                assert result["metrics"]["whisper_inference_seconds"] == 0
                frozen = read_json(folder / "ctc-replay.json")
                assert public_lines(frozen["occurrences"]) == document["lines"]
                assert public_lines(result["occurrences"]) == document["lines"]
                assert [e for e in events if e["type"] == "snapshot"][-1][
                    "lines"
                ] == document["lines"]
                evidence = read_json(folder / "llm/evidence.json")
                record.update(
                    lines=len(result["occurrences"]),
                    candidates=len(result["assignments"]),
                    evidence_runs=len(evidence["records"]),
                    verification="frozen_artifacts_only",
                )

            else:
                assert (
                    events[-1]["type"] == "failed"
                    and not (folder / "result.json").exists()
                )
                record["error"] = run["error"]
            checks.append(record)
    first = read_json(out / "M01/ordered/llm/alignment.json")
    offline = read_json(out / "offline-replay/alignment.json")
    assert first["lines"] == offline["lines"]
    assert (
        read_json(out / "offline-replay/result.json")["metrics"]["llm_cache_hits"] == 1
    )
    secret_clean = None
    if key_file:
        secret = key_file.read_text(encoding="utf-8-sig").strip()
        assert secret
        assert all(
            secret not in p.read_text(encoding="utf-8", errors="ignore")
            for p in out.rglob("*")
            if p.is_file()
        )
        secret_clean = True
    save_json(
        out / "artifact-verification.json",
        dict(
            jobs=checks,
            offline_public_lines_identical=True,
            credential_scan_clean=secret_clean,
            source_hashes={
                str(p.relative_to(ROOT)): sha256(p)
                for p in (ROOT / "pyroller").rglob("*.py")
            },
        ),
    )
    for row in checks:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file", type=Path)
    main(parser.parse_args().key_file)
