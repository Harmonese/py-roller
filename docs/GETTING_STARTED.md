# 安装与第一首歌

本教程带你准备环境、安装模型，然后用歌曲和纯文本歌词生成一个 LRC 文件。

## 1. 准备环境

| 依赖 | 用途 |
|---|---|
| Python 3.10、3.11 或 3.12 | 运行 PyRoller；目前不接受 Python 3.13 及以上 |
| FFmpeg | 解码歌曲；`ffmpeg` 需要在 PATH 中 |
| C++17 编译器 | 构建本地对齐扩展 |
| 可用磁盘与网络 | 下载独立的神经模型，并保存推理缓存 |

当前发布工作流只上传源码包。即使使用 `pip install`，也可能在本机构建扩展：macOS 需要 Xcode Command Line Tools，Linux 需要支持 C++17 的编译器，Windows 需要 MSVC C++ Build Tools。神经依赖的实际平台支持还取决于 PyTorch 和 CTranslate2；本机测试不能代替其他平台验证。

macOS 可以先准备：

```bash
xcode-select --install
brew install ffmpeg
```

Linux 或 Windows 上，请通过系统的软件包管理方式安装 FFmpeg 和对应编译工具。确认解释器和 FFmpeg 可用：

```bash
python3.12 --version
ffmpeg -version
```

模型不包含在 Python 安装包里，模型和运行缓存需要数 GiB 磁盘。实际开销取决于所选语言、音轨和歌曲长度；这里不提供未经同机测量的内存或速度承诺。

## 2. 安装 PyRoller

创建虚拟环境并安装 0.11.0：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'py-roller==0.11.0'
```

Windows PowerShell 使用已安装的受支持 Python 创建环境，并改为执行 `.venv\Scripts\Activate.ps1`。下面所有 `python` 和 `py-roller` 命令都应在同一虚拟环境内执行。

如果已经取得项目源码，也可以在项目根目录安装当前 checkout：

```bash
python -m pip install .
```

## 3. 准备模型并检查环境

默认流程使用 Whisper large-v3 和英文 CTC：

```bash
py-roller models download
py-roller doctor
```

`download` 下载当前配置需要的模型。`doctor` 只检查环境和文件，不下载、不加载神经权重；如果检查失败，按输出的修复命令处理。中文或其他语言请先按[语言配置](GUIDE.md#语言配置)准备对应模型。

本教程假设你没有保存自定义设置，也没有设置 `PYROLLER_*` 配置环境变量。已有设置时，先运行 `py-roller config show` 查看实际生效值与来源。

## 4. 准备歌词

创建 UTF-8 的 `lyrics.txt`，写入歌曲实际演唱的歌词，每个演唱短句一行。不包含 LRC 时间戳。空行和 `[Verse]`、`[Chorus]` 一类段落标题会被忽略。

下面仅演示文本格式：

```text
Morning light across the water
We are on our way
Morning light across the water
We are on our way
```

默认的 `ordered` 模式要求顺序、歌词内容和重复次数与演唱一致。副歌唱两遍，文本里也应写两遍。如果只有未展开重复的歌词集合，使用 `unordered`，见[模式选择](GUIDE.md#模式选择)。

歌词不能直接使用带时间戳的 `.lrc` 文件；请另存一份去掉时间戳的纯文本。原歌词与音频不会被覆盖。

## 5. 运行

```bash
py-roller align song.mp3 lyrics.txt
```

歌曲、歌词路径相对于当前目录解析。路径有空格时加引号：

```bash
py-roller align 'My Song.mp3' 'My Lyrics.txt'
```

运行时会显示实际配置、模型准备及处理阶段。第一次可能需要下载模型，后续运行可复用匹配的缓存。阶段音频时钟表示当前阶段处理到哪里，不是全任务完成百分比。

任务结束后，stdout 只有最终 LRC 的绝对路径；进度、摘要和提醒在 stderr 中显示。

## 6. 检查结果

每次运行在 `./py-roller-output/` 中创建独立目录，包含：

- `result.lrc`：已有时间位置的歌词，可导入播放器或编辑器。
- `report.txt`：未定位的歌词、保留粗时间的歌词和阶段耗时。
- `alignment.json`：包含定位与未定位信息的结构化结果。

如果要指定位置，传入一个尚不存在的目录：

```bash
py-roller align song.mp3 lyrics.txt -o results/first-song
```

`-o` 接受目录，不是 `.lrc` 文件名。重新运行时使用新目录；已完成的有效模型证据仍可复用。

计算完成不表示每句都已找到。先查看报告中的未定位项目，再核听定位结果；粗时间和经过 CTC 细化的时间都需要复核。完整解释见[结果说明](RESULTS.md)。

## 下一步

- [使用指南](GUIDE.md)：语言、人声分离、模型、离线与常用设置。
- [LLM 后端](LLM_BACKEND.md)：接入自己的服务地址和模型。
- [故障排查](TROUBLESHOOTING.md)：安装失败、缓存缺失和结果问题。
