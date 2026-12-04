# 工作目录与实验产物索引

生产代码只在 `pyroller/`，正式回归在 `tests/`。本机音频、概率数组、API 请求及结果统一在被 Git 忽略的 `py-roller-artifacts/`，不进入发行包。旧证据在 `src-reconstruct/artifacts/` 保留原路径。

## 当前 LLM 工作

|目录 / 工具|用途|
|---|---|
|`py-roller-artifacts/llm-mainline-20261204/`|当前主流程回放、LRC、公开 JSON、英文回归及工程验证|
|`research/scripts/check_llm_replay.py`|当前正式 LLM pipeline 的无网络回放；`--file-engine` 可额外验证真实音频文件入口|
|`research/scripts/llm_recall_prompt.py`|恢复优先提示对照；与生产共享提示构造和对应结构校验|
|`py-roller-artifacts/llm-recall-retry-20261204/`|五组重试，含直连检查、成功结果、失败及一组明确标注的复用结果|
|`py-roller-artifacts/llm-recall-prompt-v2/`|新提示首次对照及流式排障记录|

旧实验以保存的 `request.json` / `response.json` 为准。重新 prepare 会使用当前共享提示；为了重现旧请求，应使用已封存请求，不覆盖旧目录。

## 冻结的历史实验

|目录 / 工具|用途|
|---|---|
|`py-roller-artifacts/llm-backend-v1/`|旧词锚点提示与严格 CTC 接纳的首版对照，非当前默认流程|
|`research/scripts/verify_llm_backend.py`|检查上述冻结产物及已保存的 CTC 回放，不调用当前算法改写旧结论|
|`py-roller-artifacts/ctc-llm-api-v1/`、`research/scripts/ctc_llm_api.py`|更早的独立 API 可行性实验|
|`research/scripts/llm_stream_transport.py`|SSE 排障工具；不代表生产已切到流式 HTTP|
|`py-roller-artifacts/mul-validation/`、`chinese-validation/`、`whisper-v3-*`|语言与 Whisper 基线、参考及缓存来源|

其余集合见各目录报告和 `docs/research/`。历史实验按批次放在上述产物根目录，不移动去改变已经记录的来源链。

## 生成目录

`dist/` 存放本地发行候选；`build/` 可重新生成，验证后可清理。`*.egg-info/` 支持当前 editable 安装，`.venv/` 是开发环境；它们不是散落的模型。`__pycache__`、pytest/ruff 缓存均被忽略。模型和推理缓存位于所选 cache root，不放入源码目录。
