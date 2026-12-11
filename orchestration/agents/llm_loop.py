"""Airymax Agents — LLM 执行回路的预算与结果映射

本模块只承载与 Agent 实例无关的回路策略：轮次预算、连败阈值、工具结果
截断与失败判定、厂商终结标记归一、终结轮 → :class:`TaskResult` 映射、
会话历史重放。

放在类外的理由：这些判定是纯函数，既被 :class:`orchestration.agents.llm.LLMAgent`
调用，也被测试与二次开发方直接引用；与 Agent 生命周期解耦后，策略调整不必
改动执行体，执行体的状态机也保持单一职责。
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from ..core.agent import AgentContext, TaskResult
from ..core.llm_cfg import model_tool_rounds

# 工具回路轮次预算，防止 LLM 反复调用工具。
# 机制与策略分离：机制给硬上限（TOOL_ROUNDS_MAX，与 agent_d 的
# rounds_resolve 同界 32）；策略经 AIRY_AGENT_TOOL_ROUNDS 收紧到具体值；
# 缺省 16（多步任务如"写→读→改→复核→删→glob 确认"每轮单工具也留足余量；
# loop-hint 在连续重复 3 次注入警告、4 次强制终止，仍能防死循环，硬上限
# 只是兜底。q8i 实测 8 轮不足以完成六步文件增删改查闭环）。
TOOL_ROUNDS_DEFAULT = 16
TOOL_ROUNDS_MAX = 32

# 终结原因规范词汇（与 commons/utils/types/llm_service_types.h 同源）：
# 厂商原生标记在进入判定前一律归一，判定不再直接比较厂商字符串。
FINISH_STOP = "stop"
FINISH_LENGTH = "length"
FINISH_FILTER = "content_filter"
FINISH_TOOLS = "tool_calls"
_FINISH_ALIASES = {
    "STOP": FINISH_STOP,
    "end_turn": FINISH_STOP,
    "stop_sequence": FINISH_STOP,
    "max_tokens": FINISH_LENGTH,
    "MAX_TOKENS": FINISH_LENGTH,
    "SAFETY": FINISH_FILTER,
    "refusal": FINISH_FILTER,
    "tool_use": FINISH_TOOLS,
}

# 单次工具结果回灌 LLM 上下文的上限（参照 Atom Code 64KiB 上限；防止大文件读取污染窗口）
MAX_TOOL_RESULT_CHARS = 64 * 1024

# 连败熔断默认阈值：连续 N 次工具调用失败即终止。
# q8i 生产实测：模型会在"不同参数/不同工具"间空转——每次失败内容都
# 不同，同指纹重复检测不触发，只能烧完全部轮数预算。连败达阈值几乎
# 必然是系统性故障（工具缺失/策略错误），继续重试没有意义。
# 环境变量 AIRY_TOOL_FAIL_LIMIT 可覆盖（非法值回退默认）。
DEFAULT_TOOL_FAIL_LIMIT = 3


def _rounds_limit(model: str = "") -> int:
    """解析一次执行的工具轮次预算。

    优先级：``AIRY_AGENT_TOOL_ROUNDS``（运维显式收紧/放宽）>
    model.yaml 当前条目的 ``tool_rounds``（配置 SSoT）>
    :data:`TOOL_ROUNDS_DEFAULT`；结果夹取到 :data:`TOOL_ROUNDS_MAX`，
    与 agent_d 的 ``rounds_resolve`` 同名同界。
    单次 execute 解析一次，运行期改配置不影响进行中的任务。
    """
    try:
        n = int(os.environ.get("AIRY_AGENT_TOOL_ROUNDS", ""))
    except ValueError:
        n = 0
    if n <= 0:
        n = model_tool_rounds(model)
    if n <= 0:
        n = TOOL_ROUNDS_DEFAULT
    return min(n, TOOL_ROUNDS_MAX)


def _tool_fail_limit() -> int:
    """连败熔断阈值（env ``AIRY_TOOL_FAIL_LIMIT``，缺省 3，下限 1）。"""
    try:
        return max(1, int(os.environ.get("AIRY_TOOL_FAIL_LIMIT", "")))
    except ValueError:
        return DEFAULT_TOOL_FAIL_LIMIT


def _result_is_error(result: str) -> bool:
    """判定工具结果是否为错误载荷（JSON 对象含 error 键）。

    纯文本结果无法判定语义，宁可漏判也不误杀正常输出；JSON 解析
    失败（含截断）同样不判失败。
    """
    try:
        parsed = json.loads(result)
    except (json.JSONDecodeError, TypeError):
        return False
    return isinstance(parsed, dict) and "error" in parsed


def _error_brief(result: str, limit: int = 160) -> str:
    """提取工具错误载荷中的可判读原因（供连败熔断回报聚合）。

    工具错误统一为 ``{"error": ...}`` JSON；解析失败时回退原文首段，
    空白折叠为单空格，便于拼进单行错误信息。
    """
    try:
        parsed = json.loads(result)
    except (json.JSONDecodeError, TypeError):
        parsed = None
    text = parsed.get("error") if isinstance(parsed, dict) else None
    if not isinstance(text, str) or not text:
        text = result
    return " ".join(text.split())[:limit]


def _truncate_tool_result(result: str) -> str:
    """按 :data:`MAX_TOOL_RESULT_CHARS` 截断工具结果并追加显式标记。"""
    if len(result) <= MAX_TOOL_RESULT_CHARS:
        return result
    return (
        result[:MAX_TOOL_RESULT_CHARS]
        + f"\n...[tool result truncated at {MAX_TOOL_RESULT_CHARS} chars]"
    )


def _finish_norm(raw: Any) -> str:
    """把厂商终结标记归一到规范词汇。

    缺失标记按 ``stop`` 处理（与 C 侧 llm_finish_reason_norm 同判）；
    未识别的标记原样返回，不丢弃上游信号，由调用方记录进 metrics。
    """
    value = str(raw or "").strip()
    if not value:
        return FINISH_STOP
    return _FINISH_ALIASES.get(value, value)


def _finish_result(content: str, finish: str, metrics: Dict[str, Any]) -> TaskResult:
    """把无工具调用的终结轮映射为 TaskResult（S-P1-09）。

    ``length`` 只拿到答案前缀：显式标记为不完整并保留前缀，供上层续写
    或调高 ``$AIRY_LLM_MAX_TOKENS`` 后重试，不得当作最终答案；``content_filter``
    是服务端安全拦截，正文不构成可用答案，按失败返回。其余标记（含未
    识别的厂商标记）按完成放行，实际标记记录在 metrics 供判读。
    """
    if finish == FINISH_LENGTH:
        return TaskResult(
            success=False,
            output=(
                content
                + "\n...[output truncated at provider token limit "
                f"(finish_reason={finish})]"
            ),
            error=(
                "model output truncated at the provider token limit; the "
                "answer is incomplete. Continue from the partial output or "
                "raise $AIRY_LLM_MAX_TOKENS and retry."
            ),
            error_code="LLM_OUTPUT_TRUNCATED",
            metrics=metrics,
        )
    if finish == FINISH_FILTER:
        return TaskResult(
            success=False,
            output=content or None,
            error=(
                "model output blocked by the provider safety filter "
                f"(finish_reason={finish}); no usable answer was produced."
            ),
            error_code="LLM_CONTENT_FILTERED",
            metrics=metrics,
        )
    return TaskResult(success=True, output=content, metrics=metrics)


def _history_messages(context: AgentContext) -> List[Dict[str, Any]]:
    """取上下文携带的会话历史（OpenAI messages 形式）。

    只重放 user/assistant 轮次：system 提示词由执行体本轮自行注入，
    避免调用方历史里的 system 与本轮策略冲突。条目须为带字符串
    role/content 的 dict，其余丢弃（协议边界校验，不猜测修形）。
    """
    out: List[Dict[str, Any]] = []
    for item in getattr(context, "history", None) or []:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            out.append({"role": role, "content": content})
    return out
