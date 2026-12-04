# 检查结果

普通 `align` 完成后，先打开 `result.lrc` 使用歌词，再查看 `report.txt` 中的未定位和粗定位项目。计算完成与人工核实是两个不同的状态。

## 输出文件

| 文件 | 用途与稳定性 |
|---|---|
| `result.lrc` | 正式行级 LRC，只包含已有时间的歌词实例 |
| `report.txt` | 人工 CLI 的检查报告，包含未定位、粗定位和耗时 |
| `alignment.json` | 稳定的 Protocol v2 结果，供应用或脚本使用 |
| `preview.lrc` | 最近一次可修订预览，可能不存在 |
| `runtime.log` | 人工 CLI 保存的脱敏 Python 日志和异常详情 |
| `events.jsonl` | 任务事件记录，事件结构遵循 Protocol v2 |
| `coarse.lrc` | 定时细化前的结果，用于诊断比较 |
| `result.json`、`run.json` | 内部诊断、运行配置、缓存身份和耗时 |
| `llm/` | LLM 后端的请求、证据、响应和接口诊断 |

`report.txt` 和 `runtime.log` 由人工 CLI 额外生成。Python API、worker 和 `align --json-events` 不生成这两项。应用接入应使用 `alignment.json` 或协议事件，不依赖内部诊断字段。

## 哪些歌词没有找到

### ordered 模式

每次输入行都是一次实例。`alignment.json` 中：

- `lines` 保存已有时间的实例。
- `unaligned_lines` 保留未定位的输入实例及原因。
- `input_line_index` 是从零开始的原文件物理行号，可用于还原输入顺序。

LRC 没有表达无时间行的方式，因此未定位实例不会写入 `result.lrc`。它们仍可在报告和结构化结果中查到。

### unordered 模式

`unobserved_lines` 保存从未定位到的歌词身份。这里的身份指归一化后相同的一句歌词，不代表重复演唱次数。

未定位原因可能来自声学证据、匹配、编码、预算或路径约束。单个 reason 不足以证明是模型没听出来；需要诊断时保留对应的运行文件。

## 重复歌词与未定位计数

假设一首歌实际唱了三次同样的副歌，只定位到一次：

| 输入方式 | 报告可以说明什么 |
|---|---|
| ordered 中明确写了三次 | 有一次已定位、两次输入实例未定位 |
| unordered 中只给了这句 | 已发现这种歌词；输入本身不能证明少了两次 |

`unobserved_lines` 在两种模式中都按身份去重。只要这句定位过一次，就不在该列表中；检查 ordered 的重复缺失应看 `unaligned_lines`。

## 粗定位与 CTC 细化

粗定位表示引擎已有可用的句首时间，但没有采用后续 CTC 细化结果。它仍会进入正式 LRC。常见标记为 `whisper_matched_words` 或 `llm_coarse`。

CTC 细化把已有歌词对应放到局部声学证据上寻找更合适的时间。细化失败时可能保留粗时间，原因可见 `timing_reason` 或内部诊断。细化成功也不等于歌词身份或时间已经被人工确认。

检查时，先听是否对应到正确的一次演唱，再听句首是否合适。`end` 是展示边界，不是精确的人声结束点；本工具不保证逐词卡拉 OK 时间。

## LLM 的上下文推断

LLM 可能根据前后文提出缺失歌词的位置。如果依据只有上下文，该项保留在 `inferred_occurrences`，不写入正式 `lines` 或 LRC。

它可能同时对应 ordered 中的一条未定位输入，所以不能把推断数量与未定位数量直接相加。`correspondence_source` 是模型自报的依据类型，也不是经过校准的置信度。

## 怎样理解摘要

摘要统计的是产出和覆盖，不是准确率。`located_instances` 表示已定位实例，`coarse_instances` 与 `refined_instances` 区分所采用的定时方式。完整字段定义见 [Protocol v2](PROTOCOL_V2.md#结果字段与计数)。

`final`、`finalized`、`status=complete` 表示计算状态。即使有漏句，甚至结果为零行，任务也可以正常完成并退出 0。人工 CLI 会提醒检查空结果或未定位项目。

## 需要进一步排查时

先记下音轨、语言、模式、后端和有问题的歌词位置，再查看[故障排查](TROUBLESHOOTING.md)。反馈时可提供相关报告片段；分享 LLM 诊断前检查其中的歌词、证据、路径和服务信息。
