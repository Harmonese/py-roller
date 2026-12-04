# CLI 参考

第一次使用先看[安装教程](GETTING_STARTED.md)，选择模式和语言看[使用指南](GUIDE.md)，输出含义看[结果说明](RESULTS.md)。

`py-roller ...` 与 `python -m pyroller ...` 等价。终端帮助、进度和错误使用英文；`py-roller --version` 查看版本。

## 生成歌词

准备 UTF-8 纯文本歌词，每个演唱短句一行，不含时间戳。默认 `ordered`，需要保留实际演唱顺序和全部重复。空行、`[Verse]` 一类段落标题不参与对齐。

```bash
py-roller align song.flac lyrics.txt
py-roller align song.flac lyrics.txt -o results/song
py-roller align song.flac lyrics.txt --mode unordered
py-roller align song.flac lyrics.txt --language zh --audio-mode vocals
```

省略 `-o` 时，在当前目录的 `py-roller-output/` 下创建带歌曲名、本地时间和随机标识的独立任务目录。`-o` 指定的是**新目录**，不是 LRC 文件；已有目录会报错。程序不覆盖歌曲旁的 LRC，也不覆盖上次结果。重新执行创建新任务，已完成且身份匹配的证据缓存仍可复用。

`align --help` 显示常用选项和示例；`align --help-all` 显示全部选项。

| 常用选项 | 内置默认值 | 含义 |
|---|---|---|
| `-o, --output` | 自动任务目录 | 保存结果和诊断的新目录 |
| `--mode` | `ordered` | 完整、有序且含全部重复；`unordered` 将文本作为歌词集合，自行发现顺序和重复 |
| `--backend` | `whisper` | Whisper 识别后匹配；`llm` 使用 CTC 证据和远端模型对应歌词 |
| `--language` | `auto` | 按**歌词文字**选择配置；可指定 `en`、`zh`、`zh-en`、`mul` |
| `--audio-mode` | `mix` | 原声；`vocals` 显式使用 Demucs 分离人声 |
| `--offline / --no-offline` | 关闭 | 禁止/允许下载和 API 请求；离线仍可执行本地计算 |
| `--quiet` | 关闭 | 仅保留最终路径、错误和结果待检查提醒 |
| `--verbose` | 关闭 | 额外显示缓存、模型位置与阶段耗时 |
| `--debug` | 关闭 | verbose 信息及脱敏异常堆栈 |

`--alignment-mode` 和 `--alignment-backend` 仍分别是 `--mode`、`--backend` 的兼容别名。quiet、verbose、debug 互斥。

| 高级选项 | 内置默认值 | 含义 |
|---|---|---|
| `--llm-base-url` | 未配置 | OpenAI-compatible API 根地址，例如 `https://host/v1` |
| `--llm-model` | 未配置 | 服务商的模型 ID |
| `--llm-api-key-env` | `PYROLLER_LLM_API_KEY` | 包含密钥的环境变量**名称**，不是密钥正文 |
| `--llm-api-key-file` | 未配置 | 单行密钥文件，优先于密钥环境变量 |
| `--llm-timeout` | `300` | 请求超时秒数，最大 1800 |
| `--cache-dir` | `~/.cache/py-roller/v1` | 模型与推理缓存根目录 |
| `--whisper-model` | 固定 large-v3 | 显式本地 faster-whisper 检查点目录 |
| `--ctc-model` | 按语言选择固定模型 | 显式本地 CTC 检查点目录 |
| `--ctc-device` | `auto` | 优先 MPS，否则 CPU；可指定 `cpu`、`mps` |
| `--cpu-threads` | `4` | CPU 推理线程预算 |
| `--previews / --no-previews` | 开启 | 是否生成可修订预览；LLM 当前只有最终快照 |
| `--json-events` | 关闭 | stdout 输出 Protocol v2 JSONL，替代人工展示 |

中文 `zh`、通用音素 `mul` 仍是实验配置；`zh-en` 需要真实混唱验收。auto 不是音频语言检测，也不保证自动区分方言。auto 使用文字脚本路由，不能可靠辨别只使用 ASCII 拉丁字母的其他语言；需要时显式使用 mul。

## 保存常用设置

```bash
py-roller config path
py-roller config show
py-roller config show --json
py-roller config set alignment_backend llm
py-roller config set llm_base_url https://host/v1
py-roller config set llm_model MODEL_ID
py-roller config set llm_api_key_file /private/path/api-key.txt
py-roller config set cache_dir /Volumes/Storage/py-roller-cache
py-roller config set previews false
py-roller config unset alignment_backend
```

默认文件为 `$XDG_CONFIG_HOME/py-roller/config.json`；未设置 XDG 时使用 `~/.config/py-roller/config.json`。文件是 JSON 对象，键使用 `EngineConfig` 字段名；`config show` 列出支持的设置及有效值的来源。数值和布尔值严格检查，不接受未知键、重复键、密钥正文或终端展示设置。

人工命令的优先级：**显式 CLI > 已支持的环境变量 > 配置文件 > 内置默认值**。配置文件中的无效设置会报错，不因上层覆盖而忽略。`--no-config` 跳过文件但仍读取环境变量；`--config FILE` 使用指定文件，两者互斥。

```bash
py-roller --config work.json align song.flac lyrics.txt
py-roller align song.flac lyrics.txt --no-config
py-roller config set language zh --config work.json
```

配置文件内相对路径以该文件所在目录为基准；`config set` 输入的路径按当前目录解析后保存。可选路径或 LLM URL/模型可用 `null` 清空，但不将 `null` 用于必填值。修改配置不会修改 shell 环境；环境变量仍覆盖时，命令会提醒。

支持的配置环境变量如下。没有列出的 `EngineConfig` 字段使用配置文件或显式参数，不会自动读取同名环境变量。

| 环境变量 | 配置字段 | Python/worker 的省略字段是否采用 |
|---|---|---|
| `PYROLLER_ALIGNMENT_BACKEND` | `alignment_backend` | 是 |
| `PYROLLER_ALIGNMENT_MODE` | `alignment_mode` | 是 |
| `PYROLLER_LLM_BASE_URL` | `llm_base_url` | 是 |
| `PYROLLER_LLM_MODEL` | `llm_model` | 是 |
| `PYROLLER_LLM_API_KEY_FILE` | `llm_api_key_file` | 是 |
| `PYROLLER_CACHE_DIR` | `cache_dir` | 否，仅人工 CLI |

密钥正文通过 `PYROLLER_LLM_API_KEY` 或 `llm_api_key_env` 指定的变量提供，不写进配置文件和命令参数。这是凭据读取，与配置值优先级分开。

**配置文件和 `PYROLLER_CACHE_DIR` 只由人工 CLI 加载。** Python API 和 `run --request` 保留既有显式选项/环境变量规则，不自动加载此文件。

## 看懂进度和结果

运行前显示输入、结果目录、实际语言配置、模式、后端、音轨，以及缺失模型。在线任务沿用自动下载行为；LLM 显示服务地址和模型，并说明可能发起远端请求。

交互终端显示单行状态；重定向时使用普通文本。CTC 和 Whisper 的音频时钟分别表示**当前阶段**处理到哪里，不是整曲任务完成百分比。模型加载、分离或 API 等待时显示阶段耗时；长等待每 15 秒报告状态，不猜测剩余时间。预览可被后续结果修订。

普通 `align` 的 stdout 仍只有最终 LRC 绝对路径，进度及摘要写 stderr，方便命令替换或管道使用。

| 文件 | 用途 |
|---|---|
| `result.lrc` | 最终已定位歌词；没有位置的行不输出 |
| `report.txt` | 人工检查入口：未定位歌词、已有原因、粗定位项目与耗时 |
| `alignment.json` | 稳定的 Protocol v2 结构化结果，保留未定位信息 |
| `preview.lrc` | Whisper 的可修订预览，可能不存在 |
| `runtime.log` | 人工任务的第三方 Python 日志与脱敏异常详情 |
| `coarse.lrc`、`run.json`、`result.json` | 细化前时间、运行信息和内部诊断 |
| `events.jsonl` | Protocol v2 事件记录 |
| `llm/` | LLM 请求、响应、证据与接口诊断，仅该后端生成 |

完成摘要不是准确率：ordered 按输入实例统计；unordered 分别统计歌词种类和演唱实例，不能推断实际漏了多少次重复。粗定位是可用的时间回退，不代表已被 CTC 核实。未定位原因原样取自引擎，不把缺失自动归因于模型。

任务完成但仍有未定位行时，退出码仍为 0，并提示人工检查。零定位明确提醒 LRC 为空。报告/日志属于 CLI 附加产物；其写入失败会警告，不撤销已经成功保存的对齐结果。

## 检查环境与准备模型

```bash
py-roller doctor
py-roller doctor --lyrics lyrics.txt
py-roller doctor --language mul --audio-mode vocals
py-roller doctor --backend llm --offline --json
py-roller models list
py-roller models download --language zh
py-roller models download --audio-mode vocals
py-roller models download --kind ctc-mul
py-roller models migrate --cache-dir /path/to/cache
py-roller models remove --kind whisper
py-roller models remove --kind whisper --apply
```

doctor 不下载、不加载神经权重、不请求 API。先给出就绪结论和阻塞项，再给修复命令；verbose 可查看全部检查。没有提供歌词的 auto 检查会明确使用英文基础配置。离线 LLM 检查不要求密钥，也不能保证某首歌的精确响应缓存已存在。SSL 可导入不代表接口可连接；ready 不保证内存、模型质量或歌曲可处理。

`models list` 不访问网络、不加载权重。`download` 和 `migrate` 默认仅处理所选任务需要的模型：Whisper 后端需要 Whisper 和所选 CTC；LLM 只需所选 CTC；`vocals` 才额外需要 Demucs。`--kind` 显式选择单个模型，`ctc` 表示所选语言的 CTC，`ctc-zh`/`ctc-mul` 指实际检查点。auto 在没有歌词时按英文处理，不下载全部语言。保存过 `offline=true` 时可用 `models download --no-offline` 显式允许下载。

Whisper 是固定 large-v3 的 CTranslate2 权重，不是 `.pt`。中文 CTC 单独托管；mul 需要 `pip install 'py-roller[mul]'` 与本机 espeak-ng。人声分离需要 `py-roller[vocals]`。模型存在性检查不等同于完整哈希校验或推理质量保证。

权重位于 `<cache-dir>/models/<kind>/<revision>/`，推理证据与分离缓存也在所选根目录。运行不隐式借用 HF/Torch 旧缓存。`migrate` 无网络导入已知旧位置，同盘优先硬链接，跨盘复制，保留源文件。

`remove` 默认仅预览，`--apply` 才删除所选固定版本的托管目录；`--kind all` 保持所选后端的 Whisper/CTC/Demucs 清理范围，不扩大到全部语言。显式模型、旧共享缓存和推理证据不会删除。删除托管目录未必释放等量磁盘空间。请在没有相关任务运行时操作。

## 应用接入与退出

```bash
python -m pyroller run --request /absolute/path/request.json
```

worker 只接受请求文件，不接受 CLI 配置覆盖。stdout 是纯 JSONL，stderr 为日志；不增加 `report.txt` 或人工终端动画。`align --json-events` 同样不生成这些人工附加产物，但仍使用人工 CLI 的选项合并规则。详见 [Protocol v2](PROTOCOL_V2.md)。

| 退出码 | 含义 |
|---|---|
| `0` | 计算完成，或检查就绪；不保证所有歌词均已定位 |
| `1` | 运行/配置错误，或 doctor 未就绪 |
| `2` | 参数语法错误；可能没有 JSONL |
| `130` | 捕获到 Ctrl+C、SIGINT 或 SIGTERM 后取消 |

失败会说明原因、下一步和已经生成的产物。debug 才在终端显示脱敏堆栈。重新运行使用新目录，复用有效缓存；不会自动重试、覆盖结果或切换后端。

SIGKILL、断电及管道断开不能保证终态。强制中断可能遗留模型管理锁或分离锁；必须确认相关进程已退出，再手动删除对应锁目录。不要仅凭文件存在判断成功，应用应检查 completed 与退出码。

## 从原 CLI 迁移

0.10 的 align、run、doctor、models 命令与长参数名继续可用。新增变化为：`-o` 可省略；人工 CLI 会读取保存的配置；模型默认下载范围按任务需求缩小。希望忽略保存设置时使用 `--no-config`，希望完全固定运行选项时仍使用 Protocol 请求或显式 Python 配置。LRC、公开结果结构、模型参数及证据缓存身份不变。

0.11 迁移细节见[迁移到 0.11](MIGRATION_0.11.md)。
