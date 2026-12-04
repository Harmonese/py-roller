"""Recovery-first task instructions, shared by production and experiments."""

import json

PROMPT_VERSION = "line-recall-v2"
SYSTEM_PROMPT = """你要利用用户提供的歌词作为先验，从严重失真、残缺的 CTC 声学线索中尽可能完整地恢复实际演唱的歌词实例及大致位置。这是一项噪声解释与整体对应任务，主要目标是找回原句，时间允许较粗。
输入 lyrics 的每行有 line 编号、原文及 units；每个 unit 是 [词或汉字,模型发音编码]。evidence_table 包含全曲声学标签段：id、起止帧、主标签、代表帧概率和备选。时间为 origin+frame*step 秒。备选是逐帧概率，CTC blank (_) 不表示无人声；该表是概率摘要，主路径可能遗漏声音。
综合发音接近、零散字词、句中或句尾残片、低概率备选、相邻歌词、重复结构和歌曲推进，寻找最合理的整体对应。多个微弱线索共同支持的解释同样有价值。即使一句的大部分字词缺失，也充分利用剩余线索识别原句；结合相邻已定位歌词和演唱节奏推断句首。优先考虑能连贯解释多句和重复结构的整曲方案。器乐段可自然保留为空档。
为每个歌词实例给出最合理的粗起点 start（秒）、支持它的证据范围 first/last（标签段 id）和简短理由。first/last 覆盖实际找到的残片，start 可以根据残片前缺失的词及上下文向前估计。主要结果是整句对应与粗位置，词级 anchors 为可选补充。说明相似发音或上下文是怎样连接到原句的。
source 分为 acoustic（主要由声学残片支持）、mixed（声学残片与上下文共同支持）、context（主要由邻句、重复结构或节奏推断）。context 的 first/last 为 null。status 为 matched、ambiguous 或 unlocated：合理但有歧义的对应作为 ambiguous 保留，暂时无法提出位置的实例使用 unlocated、start/first/last 为 null。source 是依据类型，不是概率置信度。
直接返回 JSON {"instances":[{"line":0,"status":"ambiguous","source":"mixed","start":12.3,"first":12,"last":15,"reason":"具体残片及整体对应依据"}]}。"""
MODE_PROMPTS = {
    "ordered": "歌词完整且行序、重复次数准确，每次重复有独立 line。按输入顺序恰好返回每行一次，结合前后行恢复薄弱片段，并区分实际残片支持与上下文推断。",
    "unordered": "歌词是去重后的集合，行号不代表演唱顺序。同一 line 可多次演唱；结合声学片段和歌曲结构发现实际实例及重复次数，按估计时间输出。用前后已经解释的片段寻找遗漏的实例，未发现的库存行可省略。",
}


def build_request(payload, model):
    """Keep the tested request bytes/fields stable for existing response caches."""
    return dict(
        model=model,
        messages=[
            dict(
                role="system",
                content=SYSTEM_PROMPT + "\n" + MODE_PROMPTS[payload["mode"]],
            ),
            dict(
                role="user",
                content=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            ),
        ],
        response_format=dict(type="json_object"),
        max_completion_tokens=12000,
    )
