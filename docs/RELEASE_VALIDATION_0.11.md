# v0.11.0 发布准备验证

日期：2026-12-04。环境：本机 macOS arm64、CPython 3.12.16。

## 版本与接口

- 包元数据、Python 版本常量、CLI 与当前协议示例统一为 0.11.0。
- Protocol 版本仍为 2；默认仍为 Whisper、ordered、原声。
- Changelog 的本轮变更归入 0.11.0，安装示例及用户文档同步更新。

## 本地验证

| 项目 | 结果 |
|---|---|
| 源码测试 | 320 通过：305 项生产测试、15 项研究工具测试 |
| 安装包外测试 | 305 项生产测试通过；确认导入来自新安装 wheel，包元数据与 CLI 均为 0.11.0 |
| 文档 | 本地链接与锚点、CLI/Python 示例和协议 JSON 校验通过；解包 sdist 后再次通过 |
| 静态检查 | Ruff F/E9、文档检查器格式、git diff --check 通过 |
| 构建 | sdist 与本机 CPython 3.12 / macOS arm64 wheel 成功 |
| 发行包 | 版本/内容检查、v0.11.0 标签一致性检查、twine check 通过 |
| 包内容 | 公开文档、协议、检查工具及 C++ 源码进入 sdist；研究、归档、旧引擎和本机产物排除 |

本轮版本准备只改动元数据和文档。生产 Python/C++ 源文件中仅更新包入口的版本常量与说明，算法及模型参数未变。

## 验证边界

本轮未重新运行歌曲、神经推理或远端 LLM API，未重新测量质量、耗时或内存。此前 LLM 与语言实验见仓库[研究索引](https://github.com/Harmonese/py-roller/tree/main/docs/research)。本机通过不代替 Python 3.10/3.11、Linux、Windows 或远端 CI 的验证。

这是本地发布准备记录；Git 提交、推送、标签创建、GitHub Release 和 PyPI 上传尚未执行。实际发布步骤见[发布指南](RELEASE.md)。
