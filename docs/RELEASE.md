# 发布指南

本文说明 PyRoller 的发布检查、构建、包外验证和远端发布流程。

## 确定本次发布内容

1. 检查工作区改动，确认待发布代码、文档、协议和迁移说明对应同一功能范围。
2. 核对 Python 依赖、可选 mul/vocals 依赖、系统工具和编译要求。保持语言的实验状态与验收结论一致。
3. 更新包元数据和 `pyroller.__version__`，把 Changelog 的待发布内容归入实际版本，填写发布日期。
4. 核对 README、安装示例和文档索引与本次版本一致；保留按版本存档的历史事实。

## 本地检查

在源码目录中准备开发环境：

```bash
python -m pip install -e '.[test,release]'
python scripts/check_docs.py
python -m pytest
python -m pyroller --version
python -m pyroller align --help
python -m pyroller align --help-all
python -m pyroller doctor --json
python -m pyroller doctor --language zh --json
python -m pyroller doctor --language mul --json
```

`doctor` 是否就绪取决于本机模型和可选依赖；缺失时记录原因，不因本机检查失败就改写测试结果。真实 mul 需要可选 Python 依赖与原生 eSpeak NG，vocals 需要 Demucs 相关依赖。默认测试不下载神经模型，不向 LLM 服务请求。

文档检查会解析命令示例、校验协议 JSON 和本地链接，不执行示例中的下载、转录或付费请求。

## 构建与包内容

使用一个没有旧产物混入的目标目录：

```bash
python -m build --outdir dist/release-check
python scripts/check_release.py dist/release-check
python -m twine check dist/release-check/*
```

检查构建日志，确认 wheel 从 sdist 构建。源码包应包含公开文档、协议 Schema/示例、检查工具、测试与 C++ 源码；不包含模型、歌曲、研究缓存和旧引擎。

解包 sdist 后，在其根目录再次执行 `python scripts/check_docs.py`。这能发现文档遗漏打包或只在仓库中有效的相对链接。

## 安装包验证

在源码目录之外创建独立环境，安装本次 wheel，再执行 CLI 冒烟与复制出的测试。确认导入来自安装包，没有借用 checkout、旧 editable 链接或本机研究目录。

C++ 扩展使 wheel 与平台及 Python 版本相关。本机 macOS wheel 只用于对应环境的验证，不能作为 Linux/Windows 通用发行物。当前 CI 分发策略是：构建 wheel 做安装检查，向 PyPI **只上传 sdist**。用户普通 pip 安装也可能需要本地编译器。

真实歌曲回放在有本机数据时单独记录。研究脚本不在发行包中；缺失数据应写成 unavailable，不能把零样本或部分回放报告为全部通过。比较缓存结果时分开网络、模型推理、搜索和总耗时。

## CI 与远端发布

测试工作流覆盖 Python 3.10、3.11、3.12 的核心算法、CLI 和协议。它不等于所有设备、神经依赖或模型质量通过验收。

发布工作流可手动触发构建验证；GitHub Release 的 published 事件才会触发 PyPI 上传，单独推送标签不会上传。工作流检查标签与源码/包版本一致，并通过受保护的 pypi environment 和 Trusted Publishing 发布 sdist。

实际发布前确认：

- 标签、源码版本、包元数据和 Changelog 一致。
- 远端 GitHub/PyPI 信任发布配置与权限可用。
- 文档安装命令与实际可取得的版本一致。
- Rolling Pebble 或其他调用方固定到已验收版本并符合 Protocol v2。
- GitHub Actions 与 PyPI 实际发布结果均已确认。

## 验证记录

为每次发布记录机器与依赖、测试范围、包外验证、可用歌曲样本及未完成项。使用带版本和日期的独立记录，不把旧主机问题或旧测试计数当作当前要求。

本次记录：[0.11.0](RELEASE_VALIDATION_0.11.md)。历史记录：[0.10.0](RELEASE_VALIDATION_0.10.md)、[0.10.3](RELEASE_VALIDATION_0.10.3.md)、[维护检查](MAINTENANCE_AUDIT.md)。研究资料从[文档索引](README.md#研究和历史)进入。
