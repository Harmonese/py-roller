# Protocol v2：应用接入

通过独立进程调用 PyRoller，适合 Rolling Pebble 或其他管理任务生命周期的应用。输入是一个请求文件，stdout 是 JSONL 事件；成功后读取 `alignment.json` 或 LRC。

协议版本为 `2`，与 Python 包版本和缓存目录版本无关。0.9 的 Protocol v1 不兼容。本文不表示相邻应用已完成迁移。

## 启动与请求

```bash
python -m pyroller run --request request.json
```

最小任务示例，假设本地已准备模型：

```json
{
  "protocol_version": 2,
  "request_id": "job-001",
  "audio": "song.flac",
  "lyrics": "lyrics.txt",
  "output": "runs/job-001",
  "options": {
    "alignment_backend": "whisper",
    "alignment_mode": "ordered",
    "language": "en",
    "audio_mode": "mix",
    "offline": true,
    "previews": true
  }
}
```

[请求 Schema](protocol-v2/request.schema.json)是字段参考，[请求文件示例](protocol-v2/request.example.json)可另存修改。音频和歌词是本机文件，不接受 URL；歌词为无时间戳 UTF-8 文本。所有路径相对于请求文件所在目录解析，展开 `~`；输出目录必须不存在，事件中的产物路径为绝对路径。

`request_id` 是调用方提供的非空标识，最多 128 字符，不含控制字符；只用于关联，不作为路径使用。未知字段、重复 JSON key、非有限数字、错误类型和错误协议版本均拒绝。

## 配置边界

`options` 使用 `EngineConfig` 字段名，例如 `alignment_mode`、`alignment_backend`、`llm_api_key_file`；人工 CLI 的 `--mode`、`--backend` 不是 JSON 键。完整配置含义见 [CLI 参考](CLI.md)，其中的终端展示选项不属于请求。

请求中显式选项优先。省略时，backend、mode、LLM URL、模型和密钥文件路径仍可能从引擎支持的环境变量取默认值。worker 不加载人工 CLI 配置文件或 CLI 专用 `PYROLLER_CACHE_DIR`。需要可重复任务时，在 `options` 中明确填写相关字段；密钥使用环境或外部文件提供。

`run` 只接受 `--request`，不接受人工 CLI 配置和运行覆盖参数。`align --json-events` 也输出纯 JSONL，但采用人工 CLI 的参数/环境/配置合并规则。两者都不生成 `report.txt` 或 `runtime.log`。

### 模式与语言

- `ordered` 为默认，歌词按实际顺序包含所有重复；每次有效输入行是一条实例。
- `unordered` 将文本当歌词集合，由引擎发现顺序与重复；输入不能决定实际重复次数。
- `language` 可选 `auto`、`en`、`zh`、`zh-en`、`mul`；auto 依据歌词文字。语言边界见[使用指南](GUIDE.md#语言配置)。

输出中的 `language` 为实际配置，不再是 auto；`timing_backend` 标识定时证据类型。简繁规范化或发音编码不替代用于显示的原文。

### LLM 请求

设置 `alignment_backend: "llm"`，并提供 `llm_base_url`、`llm_model`，以及 `llm_api_key_env` 或 `llm_api_key_file`。请求中不接受密钥值；密钥文件的相对路径也以请求文件为基准。

LLM 使用同一 Protocol v2，当前只有一次最终快照，不运行 Whisper、不自动回退。离线只可重放完整请求匹配的有效响应。服务能力、数据流与预算见 [LLM 后端](LLM_BACKEND.md)。

## 输出通道与公共信封

stdout 每行一个 UTF-8 JSON 对象，无前缀。stderr 单独收集日志；不要合并后解析。每条事件包含：

```json
{"protocol_version":2,"engine":"py-roller","engine_version":"0.11.0","request_id":"job-001","sequence":1,"type":"started"}
```

`engine_version` 为实际包版本，示例值不是协议固定值。`sequence` 在一次调用内从 1 开始严格递增。客户端检查版本、任务标识和序号，允许新增字段，不依赖 JSON key 顺序或 stderr 文本。

| type | 主要字段 | 客户端处理 |
|---|---|---|
| `started` | 公共信封 | 任务开始，尚未证明输入有效 |
| `progress` | `stage`；可选 `duration`、`audio_available_until`、`cached` | 展示当前阶段 |
| `snapshot` | `revision`、`final`、`audio_available_until`、`lines`；可带未定位和计数信息 | 替换完整快照 |
| `completed` | `revision`、`artifacts`、`summary`、`metrics` | 计算和产物写入成功 |
| `failed` | `code`、`message` | 失败，不把最后预览当最终结果 |
| `cancelled` | `code: cancelled`、`message` | 取消，完整缓存可保留 |

[事件 Schema](protocol-v2/event.schema.json)定义结构。当前阶段包括 preflight、separation、decode、models、ctc、whisper、llm、alignment、save；客户端应能显示未知阶段。

正常顺序为 started → 若干 progress/snapshot → 最终 snapshot → completed。失败或取消可发生在未结束的阶段；正常可捕获调用恰有一个终态，之后不再发事件。

`audio_available_until` 是当前阶段的音频时钟。CTC 整曲完成后才进入 Whisper，不能把不同阶段的值当单调总进度。快照中的时钟表示当时可用的证据范围。

## 快照与歌词实例

每次收到快照，同时替换 `lines`、`unaligned_lines`（如有）、`unobserved_lines`、`inferred_occurrences` 和摘要。它是完整状态，不是增量追加。预览可以撤回、改身份或移动时间。

[结果 Schema](protocol-v2/alignment.schema.json)中的单行示例：

```json
{"occurrence_id":"input-000001","line_id":"line-example","input_line_index":0,"text":"Morning light","start":12.3,"end":14.1,"status":"needs_review","finalized":true,"content_status":"text_matched_unverified","timing_status":"ctc_supported_unverified","timing_method":"local_ordered_ctc"}
```

- `line_id` 表示归一化歌词身份，相同文本的重复演唱共享它。
- ordered 的 `occurrence_id` 来自输入物理行，在同任务预览间稳定；`input_line_index` 从零开始，含原文件空行和标题所占的行号。
- unordered 的实例 ID 不能用于跨 revision 合并；两种模式都应替换快照。
- 时间单位是秒。`start` 是 LRC 起点；`end` 是展示边界，不是精确发声结束。

中间行可以为 `tentative`，最终行为 `needs_review`。`final`、`finalized` 表示计算状态，不表示识别或时间已确认。`content_status`、`timing_status`、`timing_method`、`timing_reason` 为诊断字符串，客户端应容忍新值。

LLM 的 `correspondence_source` 可表示 acoustic/mixed；它是模型自报依据，不是校准置信度。`llm_coarse` 表示保留粗时间，`anchored_ctc` 表示采用精调；都应保留待复核语义。纯 context 提议只在 `inferred_occurrences` 中展示。

## 结果字段与计数

`alignment.json` 包含公共信封（无 sequence/type）、`status: complete`、`duration`、`lines`，以及模式、语言等信息。[完整示例](protocol-v2/alignment.example.json)使用自编歌词与演示时间，不是实际识别结果。

| 字段 | 含义 |
|---|---|
| `lines` | 已有时间的演唱实例；只有这些写入正式 LRC |
| `unaligned_lines` | ordered 未定位的输入实例，包含 occurrence/line ID、物理行号、text、reason |
| `unobserved_lines` | 从未定位到的歌词身份，按 line ID 去重；包含 text、reason |
| `inferred_occurrences` | LLM 纯上下文提议，不进 LRC；可与未定位实例在含义上重叠 |
| `alignment_mode` | 实际 ordered/unordered 模式 |
| `alignment_backend` | 实际 whisper/llm 后端 |

summary 全部为产出或覆盖计数，不能当准确率：

| summary 字段 | 含义 |
|---|---|
| `lines`、`located_instances` | 已定位实例数，两者相同 |
| `duration` | 音频时长，秒 |
| `input_lines` | ordered 为有效输入实例数；unordered 为去重歌词身份数 |
| `coarse_instances` | 采用 whisper_matched_words 或 llm_coarse 时间的实例数 |
| `refined_instances` | 采用已知 CTC 细化方法的实例数，不表示人工正确 |
| `other_timing_instances` | 其余定时方式实例数；三类定时数量之和等于已定位数 |
| `unlocated_input_lines` | ordered 为未定位实例数；unordered 为从未定位的身份数 |
| `unobserved_lines` | 从未定位的歌词身份数；重复三次只找到一次时不计入该项 |
| `inferred_instances` | 纯上下文提议数，不能加到已定位数或未定位数当独立实例 |

reason 是诊断，不应直接转成“声学模型没听出”。可能出现 pending_audio、insufficient_evidence、region_budget_or_empty、overlapping_assignment、llm_unlocated、llm_context_only、timing_order_conflict 等；客户端应保留未知值。unordered 的身份未发现不能推出漏唱了几次。

## 文件与成功条件

`completed.artifacts` 含 lrc、alignment、diagnostics、run、events 五个绝对路径。稳定公开结果为 `alignment.json`；`result.json`、`run.json` 是内部诊断。metrics 中耗时单位为秒，cache_hits 为次数；不要把网络、模型和不同缓存条件混成一个速度结论。

客户端必须同时确认 **completed 事件和进程退出码 0**。最终快照不是提交信号，后续文件或管道写入仍可能失败。非零退出或 EOF 前没有终态都属于异常。空 lines 是合法成功，计算完成不保证歌词覆盖。

请求尚未通过校验时，失败事件使用引擎生成的 request_id，调用方应通过所属进程关联任务。语法错误可能只写 stderr 并退出 2。退出码完整说明见 [CLI 参考](CLI.md#应用接入与退出)。

## 取消、重试和并发

CLI 捕获 SIGINT/SIGTERM 后尝试发送 cancelled 并退出 130；神经原生调用可能延迟响应。应用可先发送信号，再按宿主平台的进程组规则处理超时。SIGKILL、断电和管道断开不能保证终态落盘。

重试使用新输出目录和新 request_id，完整的有效证据可以复用。当前不支持续写目录、修改运行中歌词、批请求或双向控制消息。

不同任务使用独立输出目录。同音源、同配置首次 Demucs 分离遇到锁时稍后重试；强制终止遗留锁需确认进程已经退出，再人工清理。

## Rolling Pebble 迁移步骤

1. 固定实际验收过的 PyRoller 包版本，准备独立运行环境和所需可选依赖。
2. 生成无时间歌词和 v2 request，明确模式、语言、后端与相关运行选项。
3. 分开读取 stdout/stderr，处理序号、完整快照、未定位和纯推断项目。
4. 确认 completed 加退出码 0 后，再导入公开结果和 LRC。
5. 写回前核对音频和歌词版本仍属于当前编辑任务，避免覆盖用户后续编辑。

0.10 到 0.11 的变化见[迁移说明](MIGRATION_0.11.md)。应用不应依赖内部候选和字符路径，也不需要以旧协议适配层接入。
