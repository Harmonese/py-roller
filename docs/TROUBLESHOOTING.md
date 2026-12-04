# 故障排查

先运行 `py-roller --version` 和 `py-roller doctor`，确认使用版本与环境。准备复现时记录原调用、歌词输入、音轨、语言和后端。

## 安装时提示编译失败

当前发布流程只上传源码包，pip 安装可能需要本地构建 C++17 扩展。检查是否使用 Python 3.10–3.12，并安装对应平台的编译工具。

macOS 使用 Xcode Command Line Tools，Linux 使用支持 C++17 的工具链，Windows 使用 MSVC C++ Build Tools。完整前提见[安装教程](GETTING_STARTED.md#1-准备环境)。如果失败来自 PyTorch 或 CTranslate2，请同时保留出错依赖的安装日志。

## 找不到 ffmpeg 或 py-roller

```bash
ffmpeg -version
python -m pyroller --version
```

FFmpeg 需要在当前进程的 PATH 中。若 `python -m pyroller` 可用而 `py-roller` 不可用，检查是否激活了安装该包的虚拟环境，以及该环境的可执行目录是否在 PATH 中。

## 模型缺失或离线任务失败

先针对实际任务检查：

```bash
py-roller doctor --lyrics lyrics.txt --audio-mode mix
py-roller models list
```

下载使用相同的语言、后端和缓存根目录。例如普通话 Whisper：

```bash
py-roller models download --backend whisper --language zh --no-offline
```

`doctor` 不下载模型。未提供歌词的 `auto` 检查只使用英文基础配置；离线仍可能需要本地运行模型。

如果旧模型还在 Hugging Face 或 Torch 缓存里，运行 `py-roller models migrate` 显式导入。没有匹配的旧模型时，迁移不能代替下载。

## 设置看起来没有生效

```bash
py-roller config show
py-roller config path
```

检查每个值的来源。人工 CLI 按显式参数、支持的环境变量、配置文件、内置默认值依次选择。`--no-config` 只跳过配置文件，环境变量仍然生效。

Python 和 `run --request` 不读取人工 CLI 的配置文件或 `PYROLLER_CACHE_DIR`。请在 `EngineConfig` 或请求 `options` 中明确传入所需值；遗漏的引擎环境默认仍可能生效。见 [Python API](PYTHON_API.md) 和 [Protocol v2](PROTOCOL_V2.md)。

## 输出目录已经存在

`-o` 必须指定尚不存在的目录。省略它可自动创建独立目录：

```bash
py-roller align song.mp3 lyrics.txt
```

任务不覆盖原歌曲旁的 LRC，也不续写上次目录。用新目录重试仍可复用有效证据缓存。

## 有漏句或 LRC 为空

先看 `report.txt`，区分未定位与保留粗时间。ordered 输入检查顺序及重复是否完整；unordered 检查歌词集合是否包含实际演唱的句子。

如果用了 `vocals`，可以另跑原声比较：特殊处理的人声可能被 Demucs 移除。根据实际歌词选择语言配置，避免把普通话和其他发音语言混为一谈。

空 LRC 也可能对应退出码 0，表示计算完成但没有定位行。未定位可能发生在模型、匹配或定时等不同阶段，不应仅凭缺失就降低阈值或断定模型能力不足。计数含义见[结果说明](RESULTS.md)。

## 时间不准或对应到错误的重复段

先核听是否选中了正确的演唱实例，再检查句首偏差。`timing_method` 可区分保留粗时间与 CTC 细化；完整诊断见 `result.json`。

`end` 是展示边界，不适合评估逐词或人声结束精度。当前 CLI 不公开实验性评分参数；报告问题时提供原输入及对应的运行诊断。

## LLM 请求失败或一直等待

核对服务地址、模型 ID、凭据来源，以及服务是否支持 Chat Completions、JSON object 输出和 `max_completion_tokens`。`doctor` 不请求远端接口，检查通过不代表网络可达。

默认超时为 300 秒；可设为大于 0、最多 1800 秒。长等待会显示状态。程序不自动重试，也不自动切回 Whisper；失败后使用新任务重试。

查看任务的 `llm/call.json` 和错误诊断，区分网络、HTTP、输出预算与结构校验失败。确切的文件可能取决于失败阶段。相关配置和预算见 [LLM 后端](LLM_BACKEND.md)。

离线重放必须命中完全相同请求的已验证响应。仅仅看到缓存目录或通过离线 doctor，不能证明某首歌可以重放。

## 提示锁被占用

模型管理和同音源的首次 Demucs 分离可能使用排他锁。先确认是否还有相应任务运行；有任务时等待它完成。

强制终止后如果确认没有相关进程，才手动清理错误信息中对应的锁目录。程序没有自动判断陈旧锁或自动回收缓存容量的机制。

## 提交问题时保留什么

提供版本、系统、调用参数、实际模式/语言/音轨/后端，以及一处能说明问题的歌词和时间。运行错误附 `runtime.log` 中的相关脱敏片段；结果问题附 `report.txt` 或 `alignment.json` 的对应条目。

LLM 的请求、响应和证据会保存在本地，可能包含整份歌词。分享前检查内容与本机路径，不提供密钥。项目问题入口见 [README](../README.md#文档)。
