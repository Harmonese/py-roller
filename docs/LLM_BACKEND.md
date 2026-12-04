# LLM 对齐后端

LLM 后端用本地 CTC 产生带时间位置的字符或音素线索，再由你配置的远端模型把线索对应到用户歌词，最后在本地细化时间。该后端不运行 Whisper。

## 配置并运行

服务需要提供 OpenAI-compatible Chat Completions 接口，支持 `response_format={"type":"json_object"}` 和 `max_completion_tokens`。模型 ID、费用和上下文容量由服务商决定。

保存非密钥设置：

```bash
py-roller config set llm_base_url https://api.example.com/v1
py-roller config set llm_model your-model-id
py-roller config set llm_api_key_env MY_LLM_API_KEY
```

在运行环境中设置 `MY_LLM_API_KEY`，或保存外部单行 UTF-8 密钥文件的路径：

```bash
py-roller config set llm_api_key_file /path/to/api-key.txt
```

密钥文件优先于密钥环境变量。配置文件保存变量名或文件路径，不保存密钥正文。

先准备当前语言的 CTC，再运行。例如英文有序歌词：

```bash
py-roller models download --backend llm --language en
py-roller doctor --backend llm --language en
py-roller align song.mp3 complete-lyrics.txt --backend llm --language en
```

`doctor` 检查本地依赖与配置，不请求 API，所以检查通过不代表接口可达。`models download --backend llm` 不下载 Whisper；选择 `vocals` 时另需人声分离依赖与模型。

歌词集合使用同一服务配置，切换模式即可：

```bash
py-roller align song.mp3 lyric-inventory.txt --backend llm --mode unordered
```

ordered 要求实际行序与所有重复，unordered 自行发现顺序和重复。两种模式使用不同任务提示与实例约束。语言、模式和后端相互独立，详见[使用指南](GUIDE.md)。

## 临时配置与应用调用

可以通过参数临时覆盖：

```bash
py-roller align song.mp3 lyrics.txt --backend llm \
  --llm-base-url https://api.example.com/v1 --llm-model your-model-id \
  --llm-api-key-env MY_LLM_API_KEY
```

地址可以是服务根路径，也可以包含完整的 `/chat/completions`；程序按该契约选择请求地址。地址不接受账号密码、query 或 fragment，远端连接应使用 HTTPS。

支持 `PYROLLER_LLM_BASE_URL`、`PYROLLER_LLM_MODEL`、`PYROLLER_LLM_API_KEY_FILE` 和 `PYROLLER_ALIGNMENT_BACKEND=llm`。配置优先级见 [CLI 参考](CLI.md#保存常用设置)。

Python 使用 `EngineConfig(alignment_backend="llm", ...)`；worker 在请求 `options` 中使用同名字段。两者不加载上面的人工 CLI 保存设置。示例见 [Python API](PYTHON_API.md#使用-llm) 与 [Protocol v2](PROTOCOL_V2.md)。

## 哪些数据会发送到服务

每曲发送一次请求，内容包括无时间歌词、内部文本编码和压缩 CTC 证据。原音频、人工参考时间和完整逐帧概率不上传。

歌词、请求、证据和响应会同时保存在本地任务目录及响应缓存中。密钥值不写入这些产物；`run.json` 可能记录密钥文件路径或环境变量名。分享诊断前检查其中的歌词、本机路径和服务信息。

## 怎样得到时间

1. 本地 CTC 为音频帧给出字符或音素概率。程序把连续标签片段压缩为带全局 ID 的证据表。
2. `line-recall-v2` 提示要求模型尽可能从残片恢复输入歌词的演唱实例，返回歌词身份、粗句首、证据范围、依据类型及可选词锚点。
3. 程序校验歌词身份、时间、证据 ID 和实例顺序。具有声学依据或声学加上下文依据的对应进入定时；纯上下文提议单列。
4. 本地 CTC 在有界窗口内细化已选实例。支持不足、无法编码、无合法路径或预算不足时，保留合法粗起点。
5. 已定位实例进入 LRC；纯上下文提议进入 `inferred_occurrences`，不写入正式 LRC。

`llm_coarse` 表示采用粗句首估计，`anchored_ctc` 表示采用 CTC 精调。两者都需要复核。精调器不重新选择歌词身份，也不负责把已经选错的重复段跳转到远处。`correspondence_source` 是模型自报依据，不是校准置信度。

粗时间非法或 ordered 时间倒退属于结构错误，不能通过“保留粗时间”接受。结果字段和计数见[结果说明](RESULTS.md)及 [Protocol v2](PROTOCOL_V2.md#结果字段与计数)。

## 预算与服务限制

| 项目 | 当前限制 |
|---|---|
| 输入内容 | 最多 250,000 个 Unicode 字符；字符预算不等于 token 预算 |
| 请求输出上限 | 12,000 completion tokens |
| HTTP 响应 | 最多 16 MiB |
| 返回实例 | 最多 `max(64, 8 × 输入行数)` |
| 单实例词锚点 | 最多 16 个 |
| 请求超时 | 默认 300 秒；`0 < llm_timeout <= 1800` |

服务仍可能因上下文容量拒绝请求。超限或结构非法会显式失败，并保留已生成的诊断。程序不自动重试、不切换服务商，也不自动回退到 Whisper。长时间等待会在人工 CLI 中显示状态；当前只有一次最终快照，没有逐句增量预览。

## 缓存与离线

响应保存在 `<cache-dir>/llm/<request-hash>/response.json`。身份包括服务地址、模型和完整请求内容；密钥不参与哈希。只有通过结构校验的响应才可缓存，重放时再次校验。

```bash
py-roller align song.mp3 lyrics.txt --backend llm --offline
```

离线禁止 API 请求和下载，仍可执行本地计算，且需要完全匹配的有效响应缓存。歌词、提示、语言编码或证据改变时可能无法命中。明确使用 `--offline` 可以使这项要求可检查；离线 doctor 本身不能保证指定歌曲的请求已缓存。

服务商在同一模型 ID 下升级模型不一定改变请求哈希。需要重新请求时，使用新的缓存根目录，或在确认无相关任务后清理确切的响应缓存目录；`models remove` 不负责删除响应缓存。

## 诊断与实现细节

`llm/` 按任务阶段保存 `input.json`、`evidence.json`、`request.json`、`response.json`、`prediction.json`、`call.json` 及错误诊断。失败得早时可能只有部分文件。

`llm_api_seconds` 记录网络等待，`llm_cache_hits` 记录响应复用，另有 prompt/completion token 和准备、对齐、总耗时。比较速度时应说明缓存状态，把网络与本地计算分开。

证据压缩遵循 CTC 规则：先合并连续相同标签，再去掉 blank；每段保留原始帧范围、代表帧概率与 top-3 备选。blank 不是无人声判断。摘要会损失信息，完整帧概率留在本地定时。

当前精调最多联合处理 32 秒，窗口两侧扩展 2 秒；句首在粗起点附近 0.5 秒范围调整，并受相邻粗起点中点和可选词锚点约束。具体路径由 `hybrid.anchors` 计算。

中文 LLM 需要完整词表以生成开放解码证据，与 Whisper 中文投影缓存隔离，可能增加内存和磁盘开销。英文及通用音素在所需编码相同时可复用既有 CTC 证据。
