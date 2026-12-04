# 从 0.10 迁移到 0.11

0.11.0 引入 LLM 后端、面向用户的 CLI 和持久配置。默认仍为 Whisper、ordered、原声。

## 人工 CLI

原有 `align`、`run`、`doctor`、`models` 和长参数名继续可用。新的短名称是 `--mode`、`--backend`：

```bash
py-roller align song.mp3 lyrics.txt --mode ordered --backend whisper
```

`-o` 可以省略，自动在 `./py-roller-output/` 下创建独立任务目录。显式输出仍是新目录，不是 LRC 文件，也不会覆盖旧任务。

普通 align 的 stdout 仍只输出最终 LRC 绝对路径。进度与摘要在 stderr；人工 CLI 增加 `report.txt` 与 `runtime.log`。机器调用和 Python 不增加这些人工文件。

## 保存的偏好会影响人工调用

0.11 新增配置文件，默认位于 `~/.config/py-roller/config.json`，或 XDG 配置根目录下。优先级是显式 CLI、支持的环境变量、配置文件、内置默认。

```bash
py-roller config show
py-roller align song.mp3 lyrics.txt --no-config
```

`--no-config` 只忽略配置文件，环境仍生效。脚本如果依赖固定设置，应显式传入所需参数；应用优先采用 Protocol 请求或 Python 配置。配置清单见 [CLI 参考](CLI.md#保存常用设置)。

## 模型准备按任务选择

`models download` 和 migrate 默认只准备当前任务需要的模型。原声任务不再默认下载 Demucs；选择 vocals 才加入分离模型。LLM 后端不需要 Whisper。检查和准备时使用与实际任务相同的后端、语言、音轨和缓存目录。

```bash
py-roller models download --backend whisper --language en
py-roller models download --backend llm --language zh
py-roller models download --audio-mode vocals
```

权重位置和既有有效缓存不因 CLI 重写而改变。旧模型继续通过显式迁移导入。检查和清理语义见[使用指南](GUIDE.md#模型与缓存)。

## 新增 LLM 后端

`--backend llm` 使用 CTC 证据和用户配置的远端模型建立对应；Whisper 仍为默认。两条后端都支持 ordered/unordered。

LLM 合法粗时间在 CTC 精调失败时保留，纯上下文提议单列且不写入 LRC。服务、凭据、数据和预算见 [LLM 后端](LLM_BACKEND.md)。

## Python 与 Protocol v2

公开入口仍是 `EngineConfig`、`align` 和 Protocol v2；协议不升级为 v3。两者不加载人工偏好文件，也不读取人工 CLI 专用 `PYROLLER_CACHE_DIR`，但省略的引擎环境默认仍可能生效。

公开结果和快照补齐 `alignment_mode`、`unobserved_lines`、`inferred_occurrences` 及覆盖摘要；ordered 的 `unaligned_lines` 继续保留输入实例。客户端按[协议说明](PROTOCOL_V2.md)容忍新增字段并替换完整快照。不能把这些计数当作准确率。

如果仍从 0.9 或重构实验版升级，先读 [0.10 迁移记录](MIGRATION_0.10.md)。
