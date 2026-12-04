# 文档索引

从安装教程开始，按需要选择使用指南、接口参考或架构说明。

## 开始使用

1. [安装与第一首歌](GETTING_STARTED.md)：准备环境、模型、歌词，生成 LRC。
2. [使用指南](GUIDE.md)：选择模式、语言、音轨，管理模型和离线任务。
3. [检查结果](RESULTS.md)：理解漏句、粗定位、重复计数和输出文件。
4. [故障排查](TROUBLESHOOTING.md)：按安装、运行和结果症状查找下一步。

## 按需查询

- [CLI 参考](CLI.md)：命令、选项、持久配置、环境变量和退出码。
- [LLM 后端](LLM_BACKEND.md)：配置自己的接口，了解数据、预算和诊断。
- [Python API](PYTHON_API.md)：在脚本中调用，并理解与 CLI 的配置差异。
- [Protocol v2](PROTOCOL_V2.md)：以子进程集成应用，接收快照和终态。
- [架构说明](ARCHITECTURE.md)：理解两个后端中的识别、对应、定时和缓存。

## 维护与升级

- [迁移到 0.11](MIGRATION_0.11.md)：人工 CLI 偏好、新产物和 LLM 接入。
- [0.10 系列迁移记录](MIGRATION_0.10.md)：旧 CLI、协议和模型管理变更。
- [发布指南](RELEASE.md)：构建、包外验证与发布步骤。
- [文档维护规范](WRITING.md)：组织、文风、事实来源与检查方法。
- [Changelog](../CHANGELOG.md)：按版本查询功能变化。
- [维护检查记录](MAINTENANCE_AUDIT.md)：带日期的工程核对结果。

## 研究和历史

[研究索引](https://github.com/Harmonese/py-roller/tree/main/docs/research)保留算法和模型实验的条件、结果及限制；它不是当前使用说明。历史 README 位于 [0.9 归档](https://github.com/Harmonese/py-roller/blob/main/docs/archive/README-0.9.md)。这些研究和归档内容保留在仓库，不随发布源码包分发。

本次验证见 [0.11.0 发布准备](RELEASE_VALIDATION_0.11.md)。历史发布验证见 [0.10.0](RELEASE_VALIDATION_0.10.md) 与 [0.10.3](RELEASE_VALIDATION_0.10.3.md)；测试计数和环境信息只对应各次记录。
