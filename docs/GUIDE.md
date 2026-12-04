# 使用指南

本文帮助你选择歌词模式、语言和音轨，并准备相应模型。默认值及全部参数见 [CLI 参考](CLI.md)。

## 模式选择

### ordered：完整的演唱顺序

默认模式将每次输入行视为一次演唱实例。歌词需要按实际顺序排列，并保留所有重复。

```bash
py-roller align song.mp3 complete-lyrics.txt --mode ordered
```

同样的副歌出现三次，就在文本中写三次。引擎按顺序定位；没有找到的输入实例保留在结构化结果中。

### unordered：歌词集合

如果歌词列出了歌曲需要的句子，但没有展开全部重复，或顺序不可靠，选择：

```bash
py-roller align song.mp3 lyric-inventory.txt --mode unordered
```

引擎从歌词集合中发现演唱顺序和重复实例。这个模式无法仅凭输入推断歌曲实际漏了几次副歌；报告中的未发现歌词按文本身份统计。两个模式的结果差异见[结果说明](RESULTS.md#重复歌词与未定位计数)。

## 语言配置

默认 `auto` 根据有效歌词文字选择配置，不从音频检测语言。

| 配置 | 用途与依赖 | 当前验证边界 |
|---|---|---|
| `en` | 英文特化，英文字符 CTC | 既有英文测试流程 |
| `zh` | 普通话，中文字符 CTC | 实验性，已有两首中文验收 |
| `zh-en` | 中英文字的有限配置，使用中文 CTC | 真实混唱质量尚待验收 |
| `mul` | 通用音素 CTC；需要 mul 可选依赖和 eSpeak NG | 实验性，已测英文、中文、俄文各一首 |

`auto` 按文字脚本路由：含其他非 ASCII 字母时选择 `mul`；否则按汉字和 ASCII 拉丁字母的组合选择 `zh`、`zh-en` 或 `en`。只使用 ASCII 拉丁字母的其他语言也可能被选为 `en`，这时应显式指定 `mul`。显式 `mul` 可以让英文或中文也使用通用音素后端。`zh` 表示普通话；同一文字体系并不充分说明方言或发音语言。

简繁转换只用于匹配和模型编码，显示结果保留输入原文。无法编码的内容会留下诊断，并按已有粗时间或未定位机制处理。

中文示例：

```bash
py-roller models download --language zh
py-roller doctor --lyrics lyrics-zh.txt
py-roller align song.mp3 lyrics-zh.txt --language zh
```

从项目源码安装多语言可选依赖：

```bash
python -m pip install '.[mul]'
brew install espeak-ng
py-roller models download --language mul
py-roller align song.mp3 lyrics.txt --language mul
```

上面的 `pip` 命令在源码目录执行；使用已发布版本时安装对应的 `py-roller[mul]`。Linux 需要安装原生 eSpeak NG 共享库，例如发行版中的 `libespeak-ng1`。原生依赖与 Python 包都应对当前运行环境可见。

`mul` 的覆盖范围不等于所有语言、方言和歌声均已验收。它通过歌词文字推断发音配置，处理同一文字体系中的混语时仍有局限。

## 原声与人声分离

默认 `mix` 直接使用原歌曲。尝试分离人声时，在源码目录安装可选依赖：

```bash
python -m pip install '.[vocals]'
py-roller models download --audio-mode vocals
py-roller align song.mp3 lyrics.txt --audio-mode vocals
```

分离由 Demucs 完成，会增加模型、计算和缓存开销。它可能改善伴奏干扰，也可能把机器人声或特殊处理的人声当作伴奏移除。判断效果时分别核听原声与分离人声的输出。PyRoller 不自动挑选或拼接两条音轨的最佳结果。

## 后端选择

默认 `whisper` 在本地转录后对应到输入歌词，再用 CTC 细化时间。`llm` 把本地 CTC 摘要发给你配置的服务来建立对应，配置步骤见 [LLM 后端](LLM_BACKEND.md)。

```bash
py-roller align song.mp3 lyrics.txt --backend whisper
py-roller align song.mp3 lyrics.txt --backend llm
```

后端、模式、语言和音轨可以分别选择。切换后端不会自动改变 ordered/unordered 要求。LLM 当前提供最终快照；Whisper 可以提供可修订预览。

## 保存常用设置

```bash
py-roller config set language zh
py-roller config set cache_dir /path/to/py-roller-cache
py-roller config show
```

`config show` 同时列出有效值和来源。临时覆盖可以直接传 CLI 参数；配置优先级与路径规则见 [CLI 配置参考](CLI.md#保存常用设置)。这些偏好只用于人工 CLI，不会自动应用到 Python 或 Protocol worker。

## 模型与缓存

默认根目录是 `~/.cache/py-roller/v1`；这里的 `v1` 表示缓存目录格式，与包版本、Protocol v2 无关。模型权重和推理证据分别保存在根目录下。

```bash
py-roller models list
py-roller models download --language zh
py-roller models migrate
```

下载按当前任务选择：Whisper 后端需要 Whisper 和所选 CTC，LLM 后端只需要所选 CTC；`vocals` 再加入 Demucs。没有歌词的 `auto` 模型准备使用英文配置。

`migrate` 从已知旧位置导入匹配的模型，不访问网络，保留源文件。没有可迁移模型时仍需要下载。正常运行不再隐式使用旧的 Hugging Face 或 Torch 模型目录。

删除前先预览：

```bash
py-roller models remove --kind whisper
py-roller models remove --kind whisper --apply
```

该操作只移除选中的托管模型，不清理证据缓存或任意自定义模型目录。确认没有相关任务运行后再操作。完整范围见 [CLI 模型管理](CLI.md#检查环境与准备模型)。

## 离线、取消与重试

```bash
py-roller align song.mp3 lyrics.txt --offline
```

离线禁止模型下载和 API 请求，仍可运行本地神经推理。Whisper 需要本地权重；LLM 另外需要完全对应本次请求的已验证响应缓存。修改歌词、模型或提示会影响请求身份，不能假定旧响应继续适用。

按 Ctrl+C 取消时，已完成的有效证据可供下次使用。重试创建新输出目录；任务不会自动续写旧目录，也不会自动切换后端。强制终止留下锁时，按[故障排查](TROUBLESHOOTING.md#提示锁被占用)处理。
