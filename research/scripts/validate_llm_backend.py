"""Six fixed main-flow LLM jobs; cached Whisper replay provides matched inputs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pyroller.hybrid.io import read_json, save_json, atomic_write, sha256
from pyroller.hybrid.matching import lyric_inventory
from pyroller.hybrid.core import align_evidence
from pyroller.hybrid.config import AlignmentSettings
from pyroller.backends.codec import Vocabulary
from pyroller.backends.phonemes import PhonemeEncoder
from validate_scoring import evaluate as pair_instances

SOURCE = ROOT / "py-roller-artifacts/mul-validation"
OUT = ROOT / "py-roller-artifacts/llm-backend-v1"
SONGS = ("M01", "M02", "M03")


def prepare():
    for sid in SONGS:
        text = (SOURCE / sid / "ordered.txt").read_text()
        atomic_write(OUT / sid / "ordered.txt", text)
        inventory = lyric_inventory(text)
        atomic_write(
            OUT / sid / "unordered.txt", "\n".join(r["text"] for r in inventory) + "\n"
        )
    save_json(
        OUT / "experiment.json",
        dict(
            songs=list(SONGS),
            language="mul",
            audio_mode="mix",
            modes=["ordered", "unordered"],
            backend="llm",
            model="gpt-6.1-sol",
            reference_in_inference=False,
            parameter_scan=False,
            source_hashes={
                str(p.relative_to(ROOT)): sha256(p)
                for p in (ROOT / "pyroller").rglob("*.py")
            },
        ),
    )


def evaluate(sid, mode, backend):
    folder = OUT / sid / mode / backend
    result = read_json(folder / "result.json")
    refs = read_json(SOURCE / sid / "reference.json")
    if mode == "ordered":
        lookup = {r["input_line_index"]: r for r in result["occurrences"]}
        pairs = [
            dict(
                index=i,
                reference=ref,
                output=lookup[i],
                error=lookup[i]["start"] - ref["start"],
            )
            for i, ref in enumerate(refs)
            if i in lookup
        ]
        missing = [dict(index=i, **r) for i, r in enumerate(refs) if i not in lookup]
        extra = []
    else:
        data = pair_instances(result["occurrences"], refs)
        pairs = data["pairs"]
        missing = data["missing"]
        extra = data["extra"]
    ev = dict(
        song=sid,
        mode=mode,
        backend=backend,
        total=len(refs),
        missing=len(missing),
        extra=len(extra),
        within_half_second=sum(abs(p["error"]) <= 0.5 for p in pairs),
        over_half_second=sum(abs(p["error"]) > 0.5 for p in pairs),
        over_two_seconds=sum(abs(p["error"]) > 2 for p in pairs),
        pairs=pairs,
        missing_details=missing,
        extra_details=extra,
        unaligned=result.get("unaligned_lines", []),
        metrics=result["metrics"],
    )
    if backend == "llm":
        ev["candidate_instances"] = len(result["assignments"])
        ev["candidate_statuses"] = dict(
            Counter(r["llm_status"] for r in result["assignments"])
        )
        ev["timing_rejections"] = dict(
            Counter(
                r["reason"]
                for r in result["unaligned_lines"]
                if r["reason"] != "llm_unlocated"
            )
        )
        if mode == "ordered":
            ev["candidate_missing"] = len(refs) - len(result["assignments"])
        else:
            raw = pair_instances(result["coarse_occurrences"], refs)
            ev["candidate_missing"] = len(raw["missing"])
            ev["candidate_extra"] = len(raw["extra"])
    save_json(folder / "evaluation.json", ev)
    return ev


def summarize():
    rows = []
    failures = []
    for sid in SONGS:
        for mode in ("ordered", "unordered"):
            for backend in ("whisper", "llm"):
                if (OUT / sid / mode / backend / "result.json").exists():
                    rows.append(evaluate(sid, mode, backend))
                elif (OUT / sid / mode / backend / "run.json").exists():
                    run = read_json(OUT / sid / mode / backend / "run.json")
                    if run["status"] == "failed":
                        failures.append(
                            dict(
                                song=sid, mode=mode, backend=backend, error=run["error"]
                            )
                        )
    save_json(OUT / "summary.json", rows)
    save_json(OUT / "failures.json", failures)
    md = [
        "# 主流程 LLM 后端：三首双模式固定验证",
        "",
        "全部原声、mul 声学配置；ordered 保留完整顺序，unordered 去重并按规范化文本排序。参考时间仅用于评估。",
        "Whisper 基线在同一 CTC/Whisper 缓存上用本轮输入重放；LLM 经真实独立 API 请求并接入锚点 CTC 定时。",
        "unordered 的缺失/额外按文本身份与重复实例配对，远处错位仍列为 >2 秒；有输出不等于正确。",
        "同名 LRC 仅作参考，尚未经本轮逐句人工核听。M01=The Veldt，M02=流水线，M03=Песня без слов。",
        "",
        "|歌曲|模式|后端|漏句|>0.5s|其中>2s|≤0.5s|额外|",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            "|"
            + "|".join(
                str(r[k])
                for k in (
                    "song",
                    "mode",
                    "backend",
                    "missing",
                    "over_half_second",
                    "over_two_seconds",
                    "within_half_second",
                    "extra",
                )
            )
            + "|"
        )
    md += ["", "## 请求失败", ""]
    md += [
        f"- {r['song']} / {r['mode']}：{r['error']}。不计入漏句统计。" for r in failures
    ] or ["无当前失败任务。"]
    md += [
        "",
        "## LLM 对应与定时损失分开",
        "",
        "候选缺失只看 LLM 返回的声学对应；定时淘汰表示已给出对应但没有得到可输出的句首。",
        "",
        "|歌曲|模式|候选实例|候选缺失|候选额外|最终漏句|定时淘汰|",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        if r["backend"] == "llm":
            md.append(
                f"|{r['song']}|{r['mode']}|{r['candidate_instances']}|{r['candidate_missing']}|{r.get('candidate_extra', 0)}|{r['missing']}|{r['timing_rejections']}|"
            )
    for r in rows:
        md += [
            "",
            f"## {r['song']} / {r['mode']} / {r['backend']}",
            "",
            f"[LRC]({r['song']}/{r['mode']}/{r['backend']}/result.lrc) · [逐句记录]({r['song']}/{r['mode']}/{r['backend']}/evaluation.json)",
            "",
            "未定位：",
        ]
        for row in r["missing_details"]:
            md.append(f"- {row['start']:.2f}s {row['text']}")
        if not r["missing_details"]:
            md.append("无。")
        md += ["", "起点误差 >0.5 秒："]
        for p in sorted(r["pairs"], key=lambda x: x["index"]):
            if abs(p["error"]) > 0.5:
                md.append(
                    f"- {p['reference']['start']:.2f}s {p['reference']['text']} → {p['output']['start']:.2f}s（{p['error']:+.2f}s，{p['output']['timing_method']}）。"
                )
        md += [
            "",
            "耗时（Whisper 为缓存算法重放，不含原始模型前向；LLM 记录真实 API 及任务总耗时）：",
            "```json",
            json.dumps(r["metrics"], ensure_ascii=False, indent=2),
            "```",
        ]
    atomic_write(OUT / "summary.md", "\n".join(md) + "\n")
    for r in rows:
        print(
            {
                k: r[k]
                for k in (
                    "song",
                    "mode",
                    "backend",
                    "missing",
                    "within_half_second",
                    "over_two_seconds",
                )
            },
            flush=True,
        )


def baseline():
    for sid in SONGS:
        old = read_json(SOURCE / sid / "mul/run.json")
        cache = Path(old["ctc_cache"])
        manifest = read_json(cache / "manifest.json")
        model = Path(old["ctc_model"])
        v = Vocabulary(
            read_json(model / "vocab.json"),
            read_json(model / "config.json")["pad_token_id"],
        )
        v.encoder = PhonemeEncoder.from_metadata(manifest["phoneme_encoding"])
        x = np.concatenate(
            [np.load(p, allow_pickle=False) for p in sorted(cache.glob("*.npy"))]
        )
        windows = [
            read_json(p)
            for p in sorted(Path(old["whisper_cache"]).glob("window-*.json"))
        ]
        for mode in ("ordered", "unordered"):
            folder = OUT / sid / mode / "whisper"
            result = align_evidence(
                (OUT / sid / (mode + ".txt")).read_text(),
                windows,
                x,
                v,
                old["frame_origin"],
                old["frame_step"],
                old["duration"],
                AlignmentSettings(alignment_mode=mode),
            )
            save_json(folder / "result.json", result)
            from pyroller.hybrid.io import lrc_text

            atomic_write(folder / "result.lrc", lrc_text(result["occurrences"]))
    summarize()


def run(key_file):
    for sid in SONGS:
        source = read_json(SOURCE / sid / "mul/run.json")
        for mode in ("ordered", "unordered"):
            folder = OUT / sid / mode / "llm"
            if folder.exists():
                print("EXISTS", sid, mode, flush=True)
                continue
            folder.parent.mkdir(parents=True, exist_ok=True)
            with (
                (folder.parent / "llm.stdout.jsonl").open("w") as out,
                (folder.parent / "llm.stderr.log").open("w") as err,
            ):
                cmd = [
                    sys.executable,
                    "-m",
                    "pyroller",
                    "align",
                    source["audio"],
                    str(OUT / sid / (mode + ".txt")),
                    "-o",
                    str(folder),
                    "--language",
                    "mul",
                    "--audio-mode",
                    "mix",
                    "--alignment-mode",
                    mode,
                    "--alignment-backend",
                    "llm",
                    "--llm-base-url",
                    "https://timicc.com/v1",
                    "--llm-model",
                    "gpt-6.1-sol",
                    "--llm-api-key-file",
                    str(key_file),
                    "--json-events",
                ]
                print("RUN", sid, mode, flush=True)
                completed = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=err)
            if completed.returncode:
                print(
                    "FAILED",
                    sid,
                    mode,
                    "see",
                    folder.parent / "llm.stderr.log",
                    flush=True,
                )
            summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "baseline", "run", "summarize"])
    parser.add_argument("--key-file", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        if not args.key_file:
            parser.error("--key-file is required")
        run(args.key_file)
    else:
        {"prepare": prepare, "baseline": baseline, "summarize": summarize}[
            args.action
        ]()
