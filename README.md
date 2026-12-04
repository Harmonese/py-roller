# PyRoller

把歌曲和无时间戳歌词对齐，生成行级 LRC。你提供歌词，PyRoller 寻找每句的演唱位置，并保留未定位的歌词供检查。

## 生成第一首歌

需要 Python 3.10–3.12、FFmpeg 和 C++17 编译器。当前发布流程只上传源码包，因此通过 pip 安装也可能需要本机构建。完整的环境准备见[安装与第一首歌](docs/GETTING_STARTED.md)。

安装 PyRoller：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'py-roller==0.11.0'
py-roller models download
py-roller doctor
py-roller align song.mp3 lyrics.txt
```

将 `lyrics.txt` 保存为 UTF-8 文本，每行一句，按实际演唱顺序写出全部重复段落。默认使用原声和本地 Whisper large-v3 流程。

完成后，终端打印 `result.lrc` 的绝对路径。结果保存在当前目录的 `py-roller-output/` 下，每次运行创建独立目录。打开同目录的 `report.txt` 查看未定位歌词和粗定位项目。详见[检查结果](docs/RESULTS.md)。

## 选择对齐方式

| 你的歌词 | 模式 | 命令 |
|---|---|---|
| 顺序与演唱一致，包含每次重复 | `ordered`，默认 | `py-roller align song.mp3 lyrics.txt` |
| 只有歌词集合，顺序或重复次数不完整 | `unordered` | `py-roller align song.mp3 lyrics.txt --mode unordered` |

需要人声分离时，先安装 `py-roller[vocals]` 对应依赖，再选择 `--audio-mode vocals`。Demucs 可能移除机器人声等特殊人声，选择方式见[使用指南](docs/GUIDE.md)。

语言配置包括英文 `en`、普通话 `zh` 和通用音素 `mul`；默认 `auto` 根据歌词文字选择。`zh`、`mul` 仍处于实验阶段；`zh-en` 的真实混唱效果尚待验收。多语言安装与选择同样见[使用指南](docs/GUIDE.md)。

## 使用自己的 LLM 服务

可选择 `--backend llm`：本地 CTC 生成带时间位置的字符或音素证据，由 OpenAI-compatible 服务把证据对应到歌词，再由本地 CTC 细化时间。该后端不运行 Whisper。歌词和压缩证据会发送到配置的服务，原音频留在本地。

服务地址、模型和凭据由你配置。完整步骤见[LLM 后端](docs/LLM_BACKEND.md)。默认后端仍为 `whisper`。

## 文档

| 想做什么 | 从这里开始 |
|---|---|
| 安装并完成一次任务 | [安装与第一首歌](docs/GETTING_STARTED.md) |
| 选择模式、语言、音轨，准备模型 | [使用指南](docs/GUIDE.md) |
| 检查漏句、粗时间与输出文件 | [结果说明](docs/RESULTS.md) |
| 处理安装、模型、接口与运行问题 | [故障排查](docs/TROUBLESHOOTING.md) |
| 查询命令、配置和退出码 | [CLI 参考](docs/CLI.md) |
| 从 Python 调用 | [Python API](docs/PYTHON_API.md) |
| 接入 Rolling Pebble 或其他应用 | [Protocol v2](docs/PROTOCOL_V2.md) |
| 理解识别、匹配和定时如何配合 | [架构说明](docs/ARCHITECTURE.md) |

更多维护与历史材料见[文档索引](docs/README.md)。问题反馈请使用 [GitHub Issues](https://github.com/Harmonese/py-roller/issues)，附上使用版本、调用方式和已检查的结果片段。

PyRoller 输出行级歌词时间，结果需要复核。它不提供逐词卡拉 OK 精度保证。项目采用 [MIT 许可证](LICENSE)。
