# 研究结论归档

这些文档描述探索过程及当时的默认配置，**不是当前版本的使用说明**。当前行为从[正式文档索引](../README.md)进入。

优先阅读：

- [恢复优先提示与粗定位主流程接入](LLM_MAINLINE_INTEGRATION.md)：模块收敛、真实响应离线回放、安装包验证及当前限制。

- [恢复优先提示词重试](LLM_RECALL_RETRY_20261204.md)：五组失败请求再次直连，俄文 unordered 有效、中文多出大量错误位置，另外三组仍网关超时。

- [恢复优先提示词验证](LLM_RECALL_PROMPT_VALIDATION.md)：直连、粗定位与旧原始输出分开比较；俄文 ordered 有效，另外五组受接口 524 阻塞。

- [LLM 主流程首版验证](LLM_BACKEND_VALIDATION.md)：双模式接入、三首真实 API 对照；定时损失与接口失败分别记录，保留 Whisper 默认。

- [mul 音素后端三首验证](MULTILINGUAL_VALIDATION.md)：英文、中文、俄文，全部 ordered 原声；通用后端与特化 en/zh 独立。

- [中文与中英混唱接入及两首验收](CHINESE_VALIDATION.md)：两首歌曲、原声/人声、两种模式的固定验证；含具体限制和资源阻塞。

- [v3 扩展验证](WHISPER_V3_EXPANDED_ZH.md)：六首十组的整体覆盖与时间取舍。其“暂不切默认”是当时的建议，随后用户决定以 v3 固定为基线。
- [v3 初轮测试](WHISPER_V3_VALIDATION.md)。
- [小词扣分与统一评分](SCORING_VALIDATION.md)、[窗口证据保全](WINDOW_EVIDENCE_VALIDATION.md)：正式默认算法的历史依据。
- [CTC 问题审视](CTC_REPAIR_PLAN.md)、[条件定时根因](CONDITIONAL_ROOT_CAUSE_AUDIT.md)：未采用的实验及局限。
- [POWER 验证](POWER_VALIDATION.md)：保留研究结果，非正式默认。
- [重构迁移记录](V1_MIGRATION.md)：历史“v1”命名不等于当前 Protocol v2。

其余文件按原有题名保留。旧报告可能引用已经退役的源码位置、旧命令或本机绝对路径；这些是历史记录，不保证其原命令仍可执行。相关源码已保存到本机整理前快照，不随发行包分发。

`src-reconstruct/` 现在仅保留被忽略的历史 artifacts，目的是保留歌曲、人声分离和证据缓存中的原始路径，避免移动多 GiB 数据并破坏来源记录。`py-roller-artifacts/` 存放新引擎实验与发布验证产物。两者都不进入 sdist/wheel。
