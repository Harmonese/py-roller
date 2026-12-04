# 迁移到 0.10.0

这是 0.9/实验版迁移到 0.10 系列的记录。当前用法见[文档索引](README.md)，0.11 的增量变化见[迁移到 0.11](MIGRATION_0.11.md)。

## 0.10.3 的模式与语言选择

0.10.3 默认 `ordered`，输入必须完整、有序并包含所有重复行。沿用旧的无序歌词集合时，请显式设置 `--alignment-mode unordered` 或请求 `options.alignment_mode: "unordered"`。环境变量 `PYROLLER_ALIGNMENT_MODE` 可设置进程默认值，显式配置优先；旧的开发名称 `inventory` 不再接受。

0.10.3 保留以上默认模式，新增 `--language zh` 普通话和 `--language mul` 通用音素后端。模型管理和 Protocol 请求 `options.language` 使用同一选择。英文既有推理配置与缓存身份保留；中文/多语言模型分别下载，不重用旧版 IPA/TTS 引擎。mul 需要 `py-roller[mul]` 与本机 espeak-ng；`zh-en` 仍是中文 CTC 的有限混唱配置。zh/mul 均处于实验阶段，真实混唱尚未验收。

这是一次明确的破坏性重写，版本是 **0.10.0**，不是此前实验文档中的“v1/1.0.0”。旧文档里的 v1 指那一阶段的重构引擎，不能用来推断当前协议版本。

| 原有入口或约定 | 0.10.0 |
|---|---|
| `python -m pyroller.cli.main ...` | `python -m pyroller ...` |
| 实验版 `py-roller audio lyrics -o out` | `py-roller align audio lyrics -o out` |
| protocol v1、`PYROLLER_EVENT` 前缀 | Protocol v2，纯 JSONL，无前缀 |
| install/config/batch 等旧 CLI | Python 环境由宿主管理；`models download`、`doctor`、单任务 `run` |
| 多语言音素/TTS、ASS | 0.10.0 重写初期仅英文 → LRC；0.10.3 新增独立中文/多语言 CTC 配置，不恢复 TTS 或 ASS |
| 旧配置对象、模型注册表 | `pyroller.engine.EngineConfig` 的运行选项 |
| `align()` 返回内部 occurrences/candidates | 返回稳定 `alignment.json` 对象，歌词为 `lines` |
| `snapshot.occurrences` | `snapshot.lines`，完整替换，不追加 |
| 以最后快照判断完成 | `completed` 加进程退出码 0 |
| 默认 large-v2 | 固定 large-v3，不自动回退 v2 |

算法研究开关从正式 CLI 移除。内部 `pyroller.hybrid` 保留算法回归与离线研究接口，不能作为产品 API 依赖。

升级后先运行 `py-roller models migrate`，将既有 CTC、v3 和 Demucs 权重导入统一托管目录；同盘优先硬链接，不再次下载，旧文件保留。运行时不再自动搜索旧位置。音频哈希与模型哈希避免错误复用，原推理缓存继续可用。原来 v2 的转录结果保留在实验产物中，需要重跑 v2 时必须自行重新下载并显式指定。

Rolling Pebble 需要按 [Protocol v2](PROTOCOL_V2.md) 更新请求生成、事件读取、终态处理和版本范围。本次没有修改相邻项目，也没有兼容适配层。

旧引擎与原型源码已从活动目录移除。历史评估和结论位于 `docs/research/`、`docs/archive/`；本机整理前源码快照位于被 Git 忽略的 `py-roller-artifacts/pre-0.10-source-20261015.tar.gz`。歌曲与证据缓存没有删除或打包发布。
