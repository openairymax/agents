# Copyright (c) 2026 SPHARX. All Rights Reserved.
"""orchestration Core — 提示预算与历史裁剪（与 llm_d 同策略）

``model.yaml`` 的 ``context_window`` 是策略来源，本模块把它换算成单次
请求的提示预算，并按“保留 system 前缀 + 最新若干轮”的规则丢弃最旧
历史。常量与判定顺序对齐 ``agentrt/daemons/llm_d/src/rpc/input_trim.c``：
同一份配置在 C 侧与 Python 侧必须得出同一个预算，不各自维护阈值。
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from .llm_cfg import model_context_window

# 单条消息的协议开销（role/分隔符等）按 4 token 估。
CTX_MSG_OVERHEAD = 4
# 为模板差异与 tokenizer 估算误差预留的固定余量。
CTX_SAFETY_TOKENS = 256
# 未显式配置输出上限时的输出预留。
CTX_RESERVE_DEFAULT = 1024
# 尾部最少保留消息数（轮数 ×2），预算再紧也保住最新轮次。
CTX_KEEP_ROUNDS_DEFAULT = 6
CTX_KEEP_ROUNDS_MAX = 1000


def _env_positive(name: str, fallback: int) -> int:
    """读取正整数环境变量；缺失或非法一律回落缺省，不把解析失败当 0。"""
    raw = os.environ.get(name, "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return fallback


def text_tokens(text: str) -> int:
    """保守估算：ASCII 4 字符/token，非 ASCII 1 token/字（与 C 侧同判）。

    纯按字节或字符数除以 4 会把中文低估到不足 1 token/字，预算系统性
    偏小，超窗请求仍被原样送给上游。
    """
    ascii_n = 0
    wide = 0
    for ch in text:
        if ord(ch) < 0x80:
            ascii_n += 1
        else:
            wide += 1
    return ascii_n // 4 + wide


def msg_tokens(msg: Dict[str, Any]) -> int:
    """估算单条消息的 token 数（含 tool_calls 参数与固定协议开销）。"""
    total = text_tokens(str(msg.get("role") or ""))
    total += text_tokens(str(msg.get("content") or ""))
    calls = msg.get("tool_calls")
    if calls:
        total += text_tokens(json.dumps(calls, ensure_ascii=False))
    return total + CTX_MSG_OVERHEAD


def prompt_budget(model: str = "", reserve: int = 0) -> int:
    """单次请求的输入预算（token）；0 表示窗口未知，不做裁剪。

    优先级与 C 侧 ``llm_budget_tokens`` 一致：显式
    ``AIRY_LLM_INPUT_BUDGET_TOKENS`` > ``context_window`` 减输出预留与
    安全余量。窗口不大于“预留 + 余量”时给窗口一半，避免预算归零后
    裁剪完全失效，同时不把输出空间压成 0。
    """
    explicit = _env_positive("AIRY_LLM_INPUT_BUDGET_TOKENS", 0)
    if explicit > 0:
        return explicit
    window = model_context_window(model)
    if window <= 0:
        return 0
    out = reserve if reserve > 0 else CTX_RESERVE_DEFAULT
    if window <= out + CTX_SAFETY_TOKENS:
        half = window // 2
        return half if half > 0 else window
    return window - out - CTX_SAFETY_TOKENS


def keep_messages() -> int:
    """尾部最少保留条数（``AIRY_LLM_INPUT_KEEP_ROUNDS`` 轮 × 2 条）。"""
    rounds = _env_positive("AIRY_LLM_INPUT_KEEP_ROUNDS", CTX_KEEP_ROUNDS_DEFAULT)
    return min(rounds, CTX_KEEP_ROUNDS_MAX) * 2


def _range_tokens(msgs: List[Dict[str, Any]], start: int, end: int) -> int:
    total = 0
    for i in range(start, end):
        total += msg_tokens(msgs[i])
    return total


def _sys_prefix(msgs: List[Dict[str, Any]]) -> int:
    """前缀 system 是行为契约（角色、工具、约束），任何情况下都保留。"""
    sys = 0
    while sys < len(msgs) and str(msgs[sys].get("role") or "") == "system":
        sys += 1
    return sys


def _tail_start(
    msgs: List[Dict[str, Any]], sys: int, budget: int, cost: int, min_keep: int
) -> int:
    """从尾部向前累计，保留满 min_keep 且再加一条即超预算时停下。"""
    start = len(msgs)
    while start > sys:
        t = msg_tokens(msgs[start - 1])
        if len(msgs) - start >= min_keep and cost + t > budget:
            break
        cost += t
        start -= 1
    if start >= len(msgs):
        start = len(msgs) - 1  # 预算连最后一条都放不下：至少留一条
    return start


def _align_start(msgs: List[Dict[str, Any]], start: int, sys: int) -> int:
    """对齐完整轮次：不以 tool 结果或带 tool_calls 的 assistant 开头。

    起点被切成“tool 结果没有对应 call”时上游会直接 400；起点是
    assistant 且前一条是 user 时一并保留，避免“答无所问”。
    """
    while start > sys:
        msg = msgs[start]
        role = str(msg.get("role") or "")
        if role == "tool" or (role == "assistant" and msg.get("tool_calls")):
            start -= 1
        else:
            break
    if (
        start > sys
        and str(msgs[start].get("role") or "") == "assistant"
        and str(msgs[start - 1].get("role") or "") == "user"
    ):
        start -= 1
    return start


def trim_messages(
    messages: List[Dict[str, Any]], budget: int, min_keep: int = 0
) -> List[Dict[str, Any]]:
    """按预算丢弃最旧历史，返回新列表；未超预算时原样返回同一对象。

    system 前缀原地保留；只可能丢 system 时不做裁剪。返回值可直接作为
    下一轮请求的 messages，调用方无需再修补工具调用配对。
    """
    if not messages or budget <= 0:
        return messages
    sys = _sys_prefix(messages)
    if sys == len(messages):
        return messages
    if _range_tokens(messages, 0, len(messages)) <= budget:
        return messages
    cost = _range_tokens(messages, 0, sys)
    keep = min_keep if min_keep > 0 else keep_messages()
    keep = min(keep, len(messages) - sys)
    start = _tail_start(messages, sys, budget, cost, keep)
    start = _align_start(messages, start, sys)
    if start <= sys:
        return messages
    return messages[:sys] + messages[start:]
