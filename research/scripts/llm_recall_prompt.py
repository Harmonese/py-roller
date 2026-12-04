"""High-recall prompt experiment on sealed v1 inputs; no production changes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pyroller.backends.llm import complete
from pyroller.config import EngineConfig
from pyroller.hybrid.io import atomic_write, lrc_text, read_json, save_json, sha256
from validate_scoring import evaluate as pair_instances

OLD = ROOT / "py-roller-artifacts/llm-backend-v1"
OUT = ROOT / "py-roller-artifacts/llm-recall-prompt-v2"
ARMS = [(s, m) for s in ("M01", "M02", "M03") for m in ("ordered", "unordered")]

from pyroller.llm.prompts import SYSTEM_PROMPT as PROMPT, MODE_PROMPTS as MODES
from pyroller.llm.correspondence import parse_response
from pyroller.llm.prompts import build_request


def validate(prediction, payload, evidence, mode):
    """Adapt the shared production contract to this frozen experiment's format."""
    lines = [
        dict(
            text=line["text"],
            words=[unit[0] for unit in line["units"]],
            line_id=f"research-{i}",
        )
        for i, line in enumerate(payload["lyrics"])
    ]
    if mode == "ordered":
        for i, line in enumerate(lines):
            line["input_line_index"] = i
    parsed = parse_response(
        prediction,
        lines,
        evidence,
        mode,
        payload["origin"],
        payload["step"],
        payload["duration"],
    )

    def legacy_row(row):
        number = row["model_instance_index"]
        item = dict(
            prediction["instances"][number],
            text=row["text"],
            occurrence_id=f"llm-{number:06d}",
        )
        if mode == "ordered":
            item["input_line_index"] = row["input_line_index"]
        if "end" in row:
            item["end"] = row["end"]
        if row.get("observed_start") is not None:
            item["observed_start"] = row["observed_start"]
        return item

    return dict(
        occurrences=[legacy_row(row) for row in parsed.located],
        unlocated=[legacy_row(row) for row in parsed.unlocated],
        structural_issues=parsed.issues,
    )


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    for sid, mode in ARMS:
        folder = OUT / sid / mode
        previous = OLD / sid / mode / "llm/llm"
        payload = read_json(previous / "input.json")
        old = read_json(previous / "request.json")
        body = old["messages"][1]["content"]
        assert json.loads(body) == payload
        request = build_request(payload, old["model"])
        assert request["messages"][1]["content"] == body
        save_json(folder / "input.json", payload)
        save_json(folder / "evidence.json", read_json(previous / "evidence.json"))
        save_json(folder / "request.json", request)
        save_json(
            folder / "seal.json",
            dict(
                request=sha256(folder / "request.json"),
                input_identical_to_previous=True,
                original_input_sha256=sha256(previous / "input.json"),
            ),
        )
    atomic_write(
        OUT / "prompt.txt",
        PROMPT + "\n\n" + json.dumps(MODES, ensure_ascii=False, indent=2),
    )
    save_json(
        OUT / "experiment.json",
        dict(
            format=2,
            arms=ARMS,
            no_reference_in_inference=True,
            ctc_evidence_changed=False,
            output_contract="whole-line ranges and coarse onset; word anchors optional",
            objective="high recall; inferred-only instances separated",
            ctc_refinement=False,
            changed_factors=["prompt", "output contract", "proxy bypass"],
            generation_options_unchanged=True,
            baseline=str(OLD),
            product_defaults_changed=False,
        ),
    )


def direct_requests():
    removed = []
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            removed.append(name)
            del os.environ[name]
    os.environ["NO_PROXY"] = "*"
    urllib.request.install_opener(
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
    )
    save_json(
        OUT / "network.json",
        dict(
            policy="direct; ProxyHandler({})",
            removed_environment_names=removed,
            global_shell_settings_changed=False,
        ),
    )


def call_arm(arm, key_file):
    sid, mode = arm
    folder = OUT / sid / mode
    if (folder / "run.json").exists():
        print("EXISTS", sid, mode, flush=True)
        return
    tick = time.perf_counter()
    try:
        request = read_json(folder / "request.json")
        assert (
            sha256(folder / "request.json")
            == read_json(folder / "seal.json")["request"]
        )
        payload = read_json(folder / "input.json")
        evidence = read_json(folder / "evidence.json")["records"]
        original = read_json(OLD / sid / mode / "llm/run.json")["config"]
        config = EngineConfig(
            alignment_backend="llm",
            llm_base_url=original["llm_base_url"],
            llm_model=request["model"],
            llm_api_key_file=key_file,
            llm_timeout=300.0,
        )
        print("CALL", sid, mode, flush=True)
        result, metrics = complete(
            config, request, folder, lambda p: validate(p, payload, evidence, mode)
        )
        result["metrics"] = dict(metrics, total_seconds=time.perf_counter() - tick)
        save_json(folder / "result.json", result)
        rows = sorted(result["occurrences"], key=lambda r: r["start"])
        atomic_write(folder / "all-proposals.lrc", lrc_text(rows))
        atomic_write(
            folder / "acoustic-mixed.lrc",
            lrc_text([r for r in rows if r["source"] != "context"]),
        )
        save_json(
            folder / "run.json",
            dict(status="complete", seconds=time.perf_counter() - tick),
        )
        print(
            "COMPLETED",
            sid,
            mode,
            len(rows),
            Counter(r["source"] for r in rows),
            flush=True,
        )
    except Exception as exc:
        save_json(
            folder / "run.json",
            dict(status="failed", error=str(exc), seconds=time.perf_counter() - tick),
        )
        print("FAILED", sid, mode, str(exc), flush=True)


def stats(rows, refs, mode):
    if mode == "ordered":
        lookup = {r["input_line_index"]: r for r in rows}
        pairs = [
            dict(
                index=i,
                reference=r,
                output=lookup[i],
                error=lookup[i]["start"] - r["start"],
            )
            for i, r in enumerate(refs)
            if i in lookup
        ]
        missing = [dict(index=i, **r) for i, r in enumerate(refs) if i not in lookup]
        extra = []
    else:
        result = pair_instances(rows, refs)
        pairs, missing, extra = result["pairs"], result["missing"], result["extra"]
    return dict(
        missing=len(missing),
        over_half=sum(abs(p["error"]) > 0.5 for p in pairs),
        over_two=sum(abs(p["error"]) > 2 for p in pairs),
        within_half=sum(abs(p["error"]) <= 0.5 for p in pairs),
        extra=len(extra),
        pairs=pairs,
        missing_details=missing,
        extra_details=extra,
    )


def evaluate():
    # Reference times are opened only after API results are saved.
    summary = []
    for sid, mode in ARMS:
        folder = OUT / sid / mode
        if not (folder / "run.json").exists():
            continue
        run = read_json(folder / "run.json")
        if run["status"] != "complete":
            summary.append(
                dict(
                    song=sid,
                    mode=mode,
                    status="failed",
                    **{k: v for k, v in run.items() if k != "status"},
                )
            )
            continue
        result = read_json(folder / "result.json")
        refs = read_json(
            ROOT / "py-roller-artifacts/mul-validation" / sid / "reference.json"
        )
        evidence_rows = [r for r in result["occurrences"] if r["source"] != "context"]
        data = dict(
            song=sid,
            mode=mode,
            status="complete",
            total=len(refs),
            source_counts=dict(Counter(r["source"] for r in result["occurrences"])),
            structural_issues=result["structural_issues"],
            all_proposals=stats(result["occurrences"], refs, mode),
            acoustic_mixed=stats(evidence_rows, refs, mode),
            metrics=result["metrics"],
        )
        previous = OLD / sid / mode / "llm/result.json"
        if previous.exists():
            old = read_json(previous)
            # Rebuild raw v1 spans from assignments, independent of old final CTC gating.
            raw = [dict(r, start=r["anchors"][0]["start"]) for r in old["assignments"]]
            data["previous_raw"] = stats(raw, refs, mode)
            data["previous_final"] = stats(old["occurrences"], refs, mode)
        whisper = read_json(OLD / sid / mode / "whisper/result.json")
        data["whisper_final"] = stats(whisper["occurrences"], refs, mode)
        current_good = {
            p["index"] for p in data["all_proposals"]["pairs"] if abs(p["error"]) <= 0.5
        }
        data["changes"] = {}
        for name in ("previous_raw", "previous_final", "whisper_final"):
            if name in data:
                old_good = {
                    p["index"] for p in data[name]["pairs"] if abs(p["error"]) <= 0.5
                }
                data["changes"][name] = dict(
                    gained=sorted(current_good - old_good),
                    lost=sorted(old_good - current_good),
                )
        save_json(folder / "evaluation.json", data)
        summary.append(data)
    save_json(OUT / "summary.json", summary)
    md = [
        "# 恢复优先提示词：固定三首、双模式",
        "",
        "全部 mul、原声、相同 CTC 摘要；同模型及生成配置，测试进程绕过代理。",
        "同时修改了提示、输出契约和连接路径，并非纯提示词单因素实验。当前仅评估 LLM 粗定位，不接 CTC 淘汰。",
        "context 为模型自报的纯上下文推断，单列且不当作声学恢复；acoustic/mixed 同样是未经人工核听的候选。",
        "",
        "|歌曲|模式|路线|漏实例|>0.5s|其中>2s|≤0.5s|额外|",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        if row["status"] != "complete":
            md.append(f"|{row['song']}|{row['mode']}|失败：{row['error']}|—|—|—|—|—|")
            continue
        for name in (
            "previous_raw",
            "previous_final",
            "whisper_final",
            "acoustic_mixed",
            "all_proposals",
        ):
            if name in row:
                r = row[name]
                md.append(
                    f"|{row['song']}|{row['mode']}|{name}|{r['missing']}|{r['over_half']}|{r['over_two']}|{r['within_half']}|{r['extra']}|"
                )
    for row in summary:
        if row["status"] != "complete":
            continue
        sid, mode = row["song"], row["mode"]
        md += [
            "",
            f"## {sid} / {mode}",
            "",
            f"依据类型（模型自报）：{row['source_counts']}。结构问题：{row['structural_issues']}。",
            f"0.5 秒达标实例变化（索引从 0 开始）：{row['changes']}。",
            f"[候选 LRC]({sid}/{mode}/acoustic-mixed.lrc) · [全部提议 LRC]({sid}/{mode}/all-proposals.lrc) · [原始输出]({sid}/{mode}/prediction.json) · [逐句对照]({sid}/{mode}/evaluation.json)",
            "",
            "```json",
            json.dumps(row["metrics"], ensure_ascii=False, indent=2),
            "```",
            "",
            "|参考起点|歌词|新粗起点|偏差|依据|",
            "|---:|---|---:|---:|---|",
        ]
        for p in sorted(row["all_proposals"]["pairs"], key=lambda p: p["index"]):
            md.append(
                f"|{p['reference']['start']:.2f}|{p['reference']['text']}|{p['output']['start']:.2f}|{p['error']:+.2f}|{p['output']['source']}|"
            )
    atomic_write(OUT / "summary.md", "\n".join(md) + "\n")
    for row in summary:
        print(
            row["song"],
            row["mode"],
            row["status"],
            {
                k: v
                for k, v in row.get("acoustic_mixed", {}).items()
                if k not in ("pairs", "missing_details", "extra_details")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "call", "evaluate"])
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output.expanduser().resolve()
    if args.action == "prepare":
        prepare()
    elif args.action == "evaluate":
        evaluate()
    else:
        if not args.key_file:
            parser.error("--key-file required")
        direct_requests()
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda arm: call_arm(arm, args.key_file), ARMS))
