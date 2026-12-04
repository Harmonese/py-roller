# Python API

通过 `pyroller.engine` 调用单首歌曲对齐。接口使用本机音频、UTF-8 无时间歌词和一个尚不存在的输出目录；返回值与 `alignment.json` 一致。

## 最小调用

```python
from pyroller.engine import EngineConfig, align

config = EngineConfig(
    alignment_backend="whisper",
    alignment_mode="ordered",
    language="en",
    audio_mode="mix",
    offline=True,
)

result = align("song.mp3", "lyrics.txt", "results/song-001", config)
for line in result["lines"]:
    print(line["start"], line["text"])

for line in result.get("unaligned_lines", []):
    print("Unlocated:", line["text"], line["reason"])
```

这个示例要求本地已有模型。`offline=True` 禁止下载和远端请求，但允许本地推理。`result["lines"]` 只包含有时间的实例；未定位信息和计数见[结果说明](RESULTS.md)。

## align 参数

调用形式：`align(audio, lyrics, output, config=None, on_event=None, *, request_id=None)`。

| 参数 | 含义 |
|---|---|
| `audio` | 本机音频路径，可传字符串或 `Path` |
| `lyrics` | UTF-8 无时间歌词文件路径 |
| `output` | 新输出目录；已经存在时抛出 `FileExistsError` |
| `config` | `EngineConfig`；省略时在调用时创建默认配置 |
| `on_event` | 可选同步回调，每次接收一个 Protocol v2 事件字典 |
| `request_id` | 可选任务标识；省略时生成，供关联事件和结果 |

路径中的 `~` 会展开，相对路径按 Python 进程的当前目录解析。函数返回公开结果对象，同时写入 LRC、结构化结果和内部诊断。人工 CLI 的 `report.txt`、`runtime.log` 不由该 API 生成。

## 配置与环境的关系

`EngineConfig` 是不可变 dataclass。显式传入的字段优先；省略的字段采用内置值，其中五项在创建对象时读取引擎环境默认：

| 字段 | 环境变量 |
|---|---|
| `alignment_backend` | `PYROLLER_ALIGNMENT_BACKEND` |
| `alignment_mode` | `PYROLLER_ALIGNMENT_MODE` |
| `llm_base_url` | `PYROLLER_LLM_BASE_URL` |
| `llm_model` | `PYROLLER_LLM_MODEL` |
| `llm_api_key_file` | `PYROLLER_LLM_API_KEY_FILE` |

密钥值另由 `llm_api_key_env` 指定的变量读取，默认是 `PYROLLER_LLM_API_KEY`。Python API 不加载人工 CLI 配置文件，也不读取 CLI 专用的 `PYROLLER_CACHE_DIR`。要固定缓存位置，请显式传 `cache_dir`。

配置文件、环境变量全集和内置默认值见 [CLI 参考](CLI.md#保存常用设置)；Python 不执行其中的配置文件合并步骤。

```python
from pathlib import Path
from pyroller.engine import EngineConfig

config = EngineConfig(
    alignment_backend="whisper",
    alignment_mode="ordered",
    language="zh",
    cache_dir=Path("cache/py-roller"),
    cpu_threads=4,
    previews=False,
)
```

`cache_dir`、`whisper_model`、`ctc_model`、`llm_api_key_file` 在创建配置时展开并解析为绝对路径。相对路径以当时的工作目录为准。选项通过构造函数校验；语言和模型的运行条件在任务准备时继续检查。

## 接收事件与处理错误

```python
from pyroller.engine import EngineConfig, align


def on_event(event):
    if event["type"] == "snapshot":
        # 每次替换完整列表；中间结果可能改变。
        visible_lines = event["lines"]
        print(event["revision"], len(visible_lines))


config = EngineConfig(alignment_backend="whisper", alignment_mode="ordered")
result = align(
    "song.mp3", "lyrics.txt", "results/song-002", config,
    on_event=on_event, request_id="job-002",
)
```

事件结构见 [Protocol v2](PROTOCOL_V2.md)。回调同步运行，应保持简短，避免阻塞推理。LLM 当前只提供一次最终快照。

成功返回表示文件写入及任务计算完成，不保证全部歌词定位。发生错误时函数会尝试写入失败事件并继续抛出异常；应用需要捕获异常，而不是把最后一次快照视为成功。取消和进程信号由宿主应用管理；CLI 的进程信号处理不会自动安装到 Python 调用者中。

## 使用 LLM

```python
from pyroller.engine import EngineConfig, align

config = EngineConfig(
    alignment_backend="llm",
    alignment_mode="ordered",
    language="en",
    llm_base_url="https://api.example.com/v1",
    llm_model="your-model-id",
    llm_api_key_env="MY_LLM_API_KEY",
)
result = align("song.mp3", "lyrics.txt", "results/llm-001", config)
```

运行前在进程环境中设置 `MY_LLM_API_KEY`。也可以传 `llm_api_key_file`；文件优先于密钥环境变量。数据流、服务要求与预算见 [LLM 后端](LLM_BACKEND.md)。

## 稳定接口边界

对外接口是 `pyroller.engine.EngineConfig`、`pyroller.engine.align` 及 Protocol v2 公开结果。`pyroller.hybrid`、LLM 内部对应对象、`result.json`、`run.json` 用于实现和诊断，可能随开发变化。需要进程隔离和取消控制的应用可使用 [Protocol worker](PROTOCOL_V2.md)。
