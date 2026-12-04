"""Replay the production LLM pipeline offline, or optionally the full file engine."""

import argparse
from pathlib import Path
import sys

import jsonschema
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pyroller.config import EngineConfig
from pyroller.engine import align
from pyroller.backends.codec import Vocabulary
from pyroller.backends.phonemes import PhonemeEncoder
from pyroller.llm.pipeline import align_llm
from pyroller.protocol import alignment_document
from pyroller.hybrid.io import atomic_write, read_json, save_json, sha256
from llm_recall_prompt import stats

CASES = [
    ("M03", "ordered", "llm-recall-prompt-v2"),
    ("M02", "unordered", "llm-recall-retry-20261204"),
    ("M03", "unordered", "llm-recall-retry-20261204"),
]


def main(output, file_engine=False):
    results = []
    for sid, mode, experiment in CASES:
        source = ROOT / "py-roller-artifacts" / experiment / sid / mode
        run = read_json(
            ROOT / "py-roller-artifacts/mul-validation" / sid / "mul/run.json"
        )
        lyrics = ROOT / "py-roller-artifacts/llm-backend-v1" / sid / (mode + ".txt")
        expected = read_json(source / "request.json")
        config = EngineConfig(
            alignment_backend="llm",
            alignment_mode=mode,
            language="mul",
            offline=True,
            previews=False,
            llm_base_url="https://timicc.com/v1",
            llm_model=expected["model"],
            llm_api_key_file=Path("/nonexistent/llm-replay-key"),
        )
        folder = output / sid / mode
        if file_engine:
            document = align(run["audio"], lyrics, folder, config)
            result = read_json(folder / "result.json")
        else:
            folder.mkdir(parents=True, exist_ok=False)
            cache = Path(run["ctc_cache"])
            manifest = read_json(cache / "manifest.json")
            model = Path(run["ctc_model"])
            vocabulary = Vocabulary(
                read_json(model / "vocab.json"),
                read_json(model / "config.json")["pad_token_id"],
            )
            vocabulary.encoder = PhonemeEncoder.from_metadata(
                manifest["phoneme_encoding"]
            )
            logp = np.concatenate(
                [np.load(p, allow_pickle=False) for p in sorted(cache.glob("*.npy"))]
            )
            result = align_llm(
                lyrics.read_text(),
                logp,
                vocabulary,
                run["frame_origin"],
                run["frame_step"],
                run["duration"],
                config,
                folder,
                lambda event: None,
            )
            result.update(language="mul", timing_backend="wav2vec2_phoneme_ctc")
            result["metrics"].update(
                ctc_inference_seconds=0.0, whisper_inference_seconds=0.0
            )
            document = alignment_document(
                result, "cached-pipeline-replay", run["duration"]
            )
            save_json(folder / "result.json", result)
            save_json(folder / "alignment.json", document)
            from pyroller.hybrid.io import lrc_text

            atomic_write(folder / "result.lrc", lrc_text(result["occurrences"]))
            save_json(
                folder / "run.json",
                dict(
                    replay_kind="cached_evidence_pipeline",
                    source_run=run,
                    raw_audio_read=False,
                    model_inference=False,
                    network=False,
                ),
            )
        assert read_json(folder / "llm/request.json") == expected
        assert (
            result["metrics"]["llm_cache_hits"] == 1
            and result["metrics"]["llm_api_seconds"] == 0
        )
        assert (
            result["metrics"]["ctc_inference_seconds"] == 0
            and result["metrics"]["whisper_inference_seconds"] == 0
        )
        raw = read_json(source / "result.json")
        coarse = [r for r in raw["occurrences"] if r["source"] != "context"]
        assert (
            len(result["coarse_occurrences"])
            == len(coarse)
            == len(result["occurrences"])
        )
        assert len(result["inferred_occurrences"]) == sum(
            r["source"] == "context" for r in raw["occurrences"]
        )
        assert [r["start"] for r in result["coarse_occurrences"]] == [
            r["start"] for r in coarse
        ]
        assert all(
            0 <= r["start"] <= r["end"] <= run["duration"] for r in document["lines"]
        )
        schema = read_json(ROOT / "docs/protocol-v2/alignment.schema.json")
        jsonschema.validate(document, schema)
        refs = read_json(
            ROOT / "py-roller-artifacts/mul-validation" / sid / "reference.json"
        )
        before = stats(coarse, refs, mode)
        after = stats(result["occurrences"], refs, mode)
        ev = dict(
            song=sid,
            mode=mode,
            raw=before,
            mainline=after,
            metrics=result["metrics"],
            source=str(source),
            no_network=True,
        )
        save_json(folder / "evaluation.json", ev)
        results.append(ev)
        print(
            sid,
            mode,
            {k: after[k] for k in ("missing", "within_half", "over_half", "over_two")},
            flush=True,
        )
    save_json(output / "summary.json", results)
    save_json(
        output / "source-hashes.json",
        {
            str(p.relative_to(ROOT)): sha256(p)
            for p in (ROOT / "pyroller").rglob("*.py")
        },
    )
    md = [
        "# LLM 新主流程离线回放",
        "",
        "生产 LLM pipeline、offline、复用 CTC 与已保存 API 响应；没有新模型推理或网络请求。",
        "同一粗定位在 CTC 失败时必须保留，context-only 仍不写入 LRC。参考只进入事后评估。",
        "",
        "|歌曲|模式|阶段|漏实例|≤0.5s|>0.5s|其中>2s|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        for stage in ("raw", "mainline"):
            x = r[stage]
            md.append(
                f"|{r['song']}|{r['mode']}|{stage}|{x['missing']}|{x['within_half']}|{x['over_half']}|{x['over_two']}|"
            )
    md.extend(["", "## 各组产物", ""])
    for r in results:
        prefix = f"{r['song']}/{r['mode']}"
        md.append(
            f"- {prefix}：[LRC]({prefix}/result.lrc) · [公开结果]({prefix}/alignment.json) · [逐句对照]({prefix}/evaluation.json)"
        )
    atomic_write(output / "summary.md", "\n".join(md) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "py-roller-artifacts/llm-mainline-20261204",
    )
    parser.add_argument(
        "--file-engine",
        action="store_true",
        help="Also decode original audio; requires mounted source volume",
    )
    args = parser.parse_args()
    main(args.output.resolve(), args.file_engine)
