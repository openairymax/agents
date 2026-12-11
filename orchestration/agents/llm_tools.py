"""Airymax Agents — LLM 工具运行面（注册、定义转换、调用与 loop 保护）

工具是执行体的外设：注册表由 :class:`orchestration.core.agent.Agent` 持有，
本模块只负责"把工具暴露给 LLM"与"把 LLM 的调用安全地落到工具上"两件事——
OpenAI function-calling 定义转换、参数 JSON 校验、同步/异步统一超时、
结果字符串化，以及连续重复调用指纹。

以 mixin 形式提供，执行体只继承它而不重写工具语义：
``class LLMAgent(ToolRuntime, Agent)``。这样工具运行面可以独立演进
（例如换用不同的 function-calling 方言），执行回路的状态机不受影响。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from typing import Any, Callable, Dict, List, Optional

from ..core.tool import tool_timeout

logger = logging.getLogger(__name__)

# 连续重复指纹只保留结果前 256 字符：足以区分"同一错误"与"同类新错误"，
# 又不会把大结果整份留在内存里随轮次增长。
_FINGERPRINT_RESULT_CHARS = 256


class ToolRuntime:
    """工具运行面 mixin：注册、定义转换、调用、重复调用指纹。"""

    _tool_schemas: Dict[str, Dict[str, Any]]
    _tool_call_fingerprints: List[Any]
    agent_id: str

    def register_tool(
        self,
        name: str,
        tool: Callable[..., Any],
        schema: Optional[Dict[str, Any]] = None,
    ) -> None:
        """注册工具。

        参数:
            name:   工具名 (LLM 看到的函数名)
            tool:   可调用对象，支持 sync / async；签名为 ``(params: dict) -> Any``
            schema: 工具描述，形如::

                    {
                      "description": "获取当前时间",
                      "parameters": {
                        "type": "object",
                        "properties": {...},
                        "required": [...]
                      }
                    }

                若省略则仅注册可调用对象，不暴露给 LLM (不可被 function-calling 调用)。
        """
        super().register_tool(name, tool)
        if schema is not None:
            self._tool_schemas[name] = schema

    def _build_tool_definitions(self) -> List[Dict[str, Any]]:
        """转换 _tool_schemas 为 OpenAI function-calling tools 列表。"""
        defs = []
        for name, schema in self._tool_schemas.items():
            defs.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": schema.get("description", ""),
                        "parameters": schema.get(
                            "parameters", {"type": "object", "properties": {}}
                        ),
                    },
                }
            )
        return defs

    async def _invoke_tool(self, name: str, raw_args: str) -> str:
        """执行单个工具调用，返回字符串化的结果。"""
        tool = self.get_tool(name)
        if tool is None:
            return json.dumps(
                {"error": f"tool '{name}' not registered"}, ensure_ascii=False
            )

        try:
            args = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError as e:
            # 畸形 arguments 显式回传（历史实现静默降级 {"_raw": ...}，
            # 工具侧 validator 只报"缺参数"，掩盖了 JSON 本身损坏的事实，
            # LLM 无法据此换策略）。错误头进入工具结果指纹，同一畸形参数
            # 重试可触发连续重复检测兜底 fast-fail。
            return json.dumps(
                {
                    "error": f"invalid tool arguments JSON: {e}",
                    "arguments_head": raw_args[:200],
                },
                ensure_ascii=False,
            )

        timeout = tool_timeout()
        try:
            if inspect.iscoroutinefunction(tool):
                result = await asyncio.wait_for(tool(args), timeout=timeout)
            else:
                result = await asyncio.wait_for(
                    asyncio.to_thread(tool, args), timeout=timeout
                )
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False, default=str)
        except asyncio.TimeoutError:
            logger.warning(
                "LLMAgent[%s] tool '%s' timed out after %.0fs",
                self.agent_id,
                name,
                timeout,
            )
            return json.dumps(
                {
                    "error": f"tool '{name}' timed out after {timeout:.0f}s",
                    "error_code": "TOOL_TIMEOUT",
                },
                ensure_ascii=False,
            )
        except Exception as e:
            logger.warning("LLMAgent[%s] tool '%s' raised: %s", self.agent_id, name, e)
            return json.dumps({"error": str(e)}, ensure_ascii=False)

    # ── 工具结果反哺控制与 loop 保护（参照 Atom Code 64KiB 上限 + ToolLoopPolicy） ──

    def _track_tool_call(self, name: str, raw_args: str, result: str) -> None:
        """记录最近一次 (工具, 参数, 结果) 指纹，供连续重复检测。

        指纹列表由 :meth:`execute` 在每次执行开始时归零。
        """
        self._tool_call_fingerprints.append(
            (name, raw_args, result[:_FINGERPRINT_RESULT_CHARS])
        )

    def _consecutive_duplicate_tool_calls(self) -> int:
        """返回最近连续重复（指纹相同）的工具调用次数。"""
        fps = getattr(self, "_tool_call_fingerprints", [])
        if not fps:
            return 0
        n = 1
        for i in range(len(fps) - 1, 0, -1):
            if fps[i] == fps[i - 1]:
                n += 1
            else:
                break
        return n
