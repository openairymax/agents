"""Airymax Agents — LLM Agent 执行体

:class:`LLMAgent` 继承 ``orchestration.core.agent.Agent`` 基类，补全三要素：
  1. LLM 调用         — 通过 ``orchestration.core.llm.LLMClient`` (OpenAI 兼容)
  2. 工具执行         — OpenAI function-calling 协议，自动回路
  3. Agent 间协作     — 复用基类 ``Message`` + ``handle_message``

执行循环 (``execute``)::

    ┌─ build messages [system, user] ─────────────────────┐
    │                                                     │
    ▼                                                     │
   LLM.chat(tools=...)                                    │
    │                                                     │
    ├── tool_calls? ──yes──► run each tool ──append──►───┘
    │                                  tool result
    ▼
   返回最终 content → TaskResult

工具调用最大 16 轮，避免无限循环：同指纹连续重复 3 次注入警告、
4 次强制终止；连败（参数/错误内容各不相同也计入）达阈值
（默认 3，``AIRY_TOOL_FAIL_LIMIT`` 可调）立即熔断并回报
``TOOL_LOOP_CONSECUTIVE_FAILURES``（含最后 K 个失败原因）；60% 轮数时
注入一次性收敛提示。契约遵循 ``01-agent-contract.md``：
``models.system2`` 用于深度思考 (t2)，``system1`` 用于快思考 (t1-f)；
分级依据见 :mod:`orchestration.core.tier`（任务类型与复杂度信号，
长度只是弱特征）。
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Set

from ..core.agent import (
    Agent,
    AgentCapability,
    AgentContext,
    AgentStatus,
    Message,
    TaskResult,
)
from ..core.cap_schema import check_input, load_caps
from ..core.ctx_budget import prompt_budget, trim_messages
from ..core.llm import LLMClient, MockLLMClient, make_llm_client
from ..core.project_context import inject_project_context
from ..core.tier import TIER_DEEP, pick_tier

from .llm_loop import (
    DEFAULT_TOOL_FAIL_LIMIT,
    FINISH_FILTER,
    FINISH_LENGTH,
    TOOL_ROUNDS_DEFAULT,
    TOOL_ROUNDS_MAX,
    _error_brief,
    _finish_norm,
    _finish_result,
    _history_messages,
    _result_is_error,
    _rounds_limit,
    _tool_fail_limit,
    _truncate_tool_result,
)
from .llm_tools import ToolRuntime

logger = logging.getLogger(__name__)


class LLMAgent(ToolRuntime, Agent):
    """调用 LLM + 执行工具的具体 Agent。

    参数:
        contract:       遵循 ``01-agent-contract.md`` 的契约 dict
                        必含 ``agent_id``；``role`` / ``models`` / ``description`` 可选
        llm:            LLM 客户端 (LLMClient / MockLLMClient)；None 时用工厂
        system_prompt:  自定义系统提示词；空则按 ``role`` 生成默认
        capabilities:   能力集合 (透传基类)

    示例::

        contract = {
            "agent_id": "pm-001",
            "role": "product_manager",
            "models": {"system1": "deepseek-flash", "system2": "deepseek-flash"},
        }
        agent = LLMAgent(contract, llm=make_llm_client())
        await agent.initialize()
        result = await agent.execute("写一份待办应用的 PRD", AgentContext("pm-001"))
    """

    def __init__(
        self,
        contract: Dict[str, Any],
        llm: Optional[Any] = None,
        system_prompt: str = "",
        capabilities: Optional[Set[AgentCapability]] = None,
    ) -> None:
        super().__init__(
            agent_id=contract.get("agent_id", "anonymous-agent"),
            capabilities=capabilities,
        )
        self.contract = contract
        # 能力声明在构造期逐条校验（S-P1-14）：类型/properties/required
        # 不合法的契约立即拒绝，不得静默进入运行期。
        self.contract_caps: Dict[str, Dict[str, Any]] = load_caps(
            contract.get("capabilities")
        )
        self._runs = 0
        self._ok = 0
        self.llm = llm if llm is not None else make_llm_client()
        self.system_prompt = system_prompt or self._default_system_prompt()

        # 工具 schema (OpenAI function-calling 格式)
        # name -> {"description":..., "parameters": {...json schema...}}
        self._tool_schemas: Dict[str, Dict[str, Any]] = {}

    # ── Agent 生命周期 ────────────────────────────────────

    async def initialize(self) -> None:
        self._status = AgentStatus.READY
        logger.debug("LLMAgent[%s] initialized, llm=%s", self.agent_id, type(self.llm).__name__)

    async def shutdown(self) -> None:
        self._status = AgentStatus.SHUTDOWN
        logger.debug("LLMAgent[%s] shutdown", self.agent_id)

    # ── 核心执行 ──────────────────────────────────────────

    @property
    def success_rate(self) -> float:
        """实测成功率（S-P1-14）：契约不得声明，调度按真实结果计分。

        无样本时返回中性先验 1.0，避免新 Agent 在加权调度中被零分淘汰。
        """
        return 1.0 if self._runs == 0 else self._ok / self._runs

    def _cap_gate(self, input_data: Any, context: AgentContext) -> Optional[TaskResult]:
        """按 ``metadata.capability`` 校验能力名与结构化输入。

        未指定能力时按自由文本任务执行（缺省形态）；指定能力必须
        命中契约声明，输入为对象时按 input_schema 校验，失败即拒绝。
        """
        meta = getattr(context, "metadata", None) or {}
        name = str(meta.get("capability") or "").strip()
        if not name:
            return None
        cap = self.contract_caps.get(name)
        if cap is None:
            return TaskResult(
                success=False,
                error=f"unknown capability: {name}",
                error_code="CAPABILITY_UNKNOWN",
            )
        if isinstance(input_data, dict):
            try:
                check_input(cap, input_data)
            except ValueError as exc:
                return TaskResult(
                    success=False,
                    error=f"capability input invalid: {exc}",
                    error_code="CAPABILITY_INPUT_INVALID",
                )
        return None

    async def execute(self, input_data: Any, context: AgentContext) -> TaskResult:
        """执行任务，并记录实测成功统计（契约成功率不再写死）。"""
        gate = self._cap_gate(input_data, context)
        result = gate if gate is not None else await self._execute(input_data, context)
        self._runs += 1
        if result.success:
            self._ok += 1
        return result

    async def _execute(self, input_data: Any, context: AgentContext) -> TaskResult:
        """执行任务：调 LLM + 工具回路，返回 TaskResult。"""
        self._status = AgentStatus.RUNNING
        self._update_activity()

        started = time.time()
        rounds = 0
        model = self._select_model(input_data, context)
        max_rounds = _rounds_limit(model)
        # 提示预算随模型固定（context_window 策略 → 输入 token 上限），
        # 每轮请求前按预算丢弃最旧历史，避免多轮工具回路把窗口挤爆。
        budget = prompt_budget(model)
        fail_limit = _tool_fail_limit()
        consecutive_failures = 0
        # 最近 K 个失败原因（K = fail_limit），熔断时一并回报，
        # 使上层无需回捞工具日志即可判读系统性故障的类型。
        recent_failures: List[str] = []
        # 工具结果指纹按单次 execute 归零：runner 主循环复用 agent
        # 处理多个请求，上一任务尾部的重复调用不得污染本任务的
        # loop 检测（与 _mid_progress_hinted 同理）。
        self._tool_call_fingerprints = []
        # 中途收敛提示按单次 execute 计数（runner 主循环复用 agent 处理
        # 多个请求，标志须在每次执行时重置，避免跨任务误跳提示）。
        self._mid_progress_hinted = False
        tool_defs = self._build_tool_definitions()

        # 项目上下文（AGENTS.md 等价物）作为 system 消息注入最前；
        # 未找到约定文件时保持原消息序列不变。会话历史紧随 system、
        # 位于本轮输入之前，使追问能读到上一轮的问答（S-P1-19）。
        messages: List[Dict[str, Any]] = inject_project_context(
            [
                {"role": "system", "content": self.system_prompt},
                *_history_messages(context),
                {"role": "user", "content": self._stringify_input(input_data)},
            ]
        )

        try:
            # P1-4：与 C 侧 agent_run_loop 的 `for (i = 0; i < limit; i++)`
            # 同口径——rounds 从 0 起算，`< max_rounds` 才是 max_rounds 轮；
            # 此前 `<=` 多跑一轮（32 轮预算实跑 33 轮）。
            while rounds < max_rounds:
                messages = trim_messages(messages, budget)
                resp = await self.llm.chat(
                    messages=messages,
                    model=model,
                    tools=tool_defs if tool_defs else None,
                )
                choice = resp.get("choices", [{}])[0]
                msg = choice.get("message", {})
                tool_calls = msg.get("tool_calls")

                # 厂商输出上限截断检测（OpenAI finish_reason=length，
                # Anthropic 兼容值 max_tokens）：长生成（大文件 fs_write
                # 的 arguments JSON）会被厂商在输出上限处截成半截。历史
                # 实现不检测截断、解析失败后静默降级 {"_raw": ...}，LLM
                # 收到误导性的"缺参数"错误后以不同内容反复重试（指纹检
                # 测不触发），直至烧完 16 轮预算——蓝图节点空转超时的
                # 直接根源。截断属确定性失败（同请求必然再次截断），
                # 一经实锤立即 fast-fail，不消耗工具轮次。
                finish = _finish_norm(choice.get("finish_reason"))
                output_truncated = finish == FINISH_LENGTH
                metrics = {
                    "model": resp.get("model", model),
                    "rounds": rounds,
                    "tokens": resp.get("usage", {}).get("total_tokens"),
                    "elapsed_ms": int((time.time() - started) * 1000),
                    "truncated": output_truncated,
                    "finish_reason": finish,
                }

                if not tool_calls:
                    content = msg.get("content", "") or ""
                    return _finish_result(content, finish, metrics)

                # 安全拦截轮不回灌工具：正文已被服务端替换，按其内容执行
                # 工具只会把污染传给下游，直接按拦截失败返回。
                if finish == FINISH_FILTER:
                    return TaskResult(
                        success=False,
                        output=None,
                        error=(
                            "model turn blocked by the provider safety filter "
                            f"(finish_reason={finish}); tool calls discarded."
                        ),
                        error_code="LLM_CONTENT_FILTERED",
                        metrics=metrics,
                    )

                # 有 tool_calls：执行工具，结果回流到 messages
                messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})
                # 结果感知 loop 保护（参照 Atom Code ToolLoopPolicy）：
                # 同一工具 + 同一参数 + 同一结果连续出现 3 次注入警告，4 次强制终止，
                # 防止模型对失败调用空转直至硬上限。
                # OpenAI 兼容 API 要求 tool 结果消息紧跟带 tool_calls 的 assistant
                # 消息，且本地 chat 模板对多 system 消息容错差；loop-hint 因此
                # 折叠进最后一条 tool 结果，不新增 system 消息（S-P1-11）。
                loop_hint = None
                # 中途收敛提示（q8i 生产实测）：模型可能在"不同参数/不同工具"间
                # 空转（指纹不同，不触发上面的连续重复检测）直至硬上限。到
                # max_rounds 的 60% 仍未收尾时注入一次性收敛提醒，引导
                # 模型停止无进展重试、基于已有工具结果给出结论。
                if rounds >= int(max_rounds * 0.6) and not getattr(
                    self, "_mid_progress_hinted", False
                ):
                    loop_hint = (
                        f"[progress-hint] 已执行 {rounds} 轮工具调用。若任务关键步骤"
                        "已完成，请停止继续调用工具，基于已有结果给出最终结论；"
                        "若某次调用持续失败，请更换策略而非重试同一思路。"
                    )
                    self._mid_progress_hinted = True
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    raw_args = fn.get("arguments", "{}")
                    if output_truncated:
                        try:
                            json.loads(raw_args)
                        except json.JSONDecodeError as e:
                            return TaskResult(
                                success=False,
                                output=None,
                                error=(
                                    f"tool '{name}' arguments truncated by "
                                    f"provider output limit (finish_reason="
                                    f"{finish}): {e}. Split the content into "
                                    "smaller writes or raise "
                                    "$AIRY_LLM_MAX_TOKENS."
                                ),
                                error_code="TOOL_ARGS_TRUNCATED",
                            )
                    tool_result = await self._invoke_tool(name, raw_args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", name),
                            "content": _truncate_tool_result(tool_result),
                        }
                    )
                    self._track_tool_call(name, raw_args, tool_result)
                    # 通用连败熔断：与同指纹重复检测互补——后者只捕获
                    # "同参同果"空转，这里捕获"次次失败但内容各异"的
                    # 系统性故障（q8i 实测主烧轮路径），达限立即终止。
                    if _result_is_error(tool_result):
                        consecutive_failures += 1
                        recent_failures.append(f"{name}: {_error_brief(tool_result)}")
                        del recent_failures[:-fail_limit]
                        if consecutive_failures >= fail_limit:
                            return TaskResult(
                                success=False,
                                output=None,
                                error=(
                                    f"tool calls failed {consecutive_failures} "
                                    "consecutive times; aborting instead of "
                                    "burning the round budget on a systemic "
                                    "failure. recent causes: "
                                    + " | ".join(recent_failures)
                                ),
                                error_code="TOOL_LOOP_CONSECUTIVE_FAILURES",
                            )
                    else:
                        consecutive_failures = 0
                        recent_failures.clear()
                    repeated = self._consecutive_duplicate_tool_calls()
                    if repeated >= 3 and loop_hint is None:
                        loop_hint = (
                            "[loop-hint] 工具调用 "
                            f"{name}({raw_args[:120]}) 连续 {repeated} 次返回"
                            " 相同结果，未取得进展。请更换策略、调整参数或"
                            " 停止重复该调用。"
                        )
                    if repeated >= 4:
                        return TaskResult(
                            success=False,
                            output=None,
                            error=(
                                f"tool loop detected: {name} returned identical result "
                                f"{repeated} times"
                            ),
                            error_code="TOOL_LOOP_DETECTED",
                        )
                if loop_hint is not None and messages[-1].get("role") == "tool":
                    messages[-1]["content"] = (
                        f"{messages[-1].get('content') or ''}\n\n{loop_hint}"
                    )
                rounds += 1
                logger.debug("LLMAgent[%s] tool round %d done", self.agent_id, rounds)

            return TaskResult(
                success=False,
                output=None,
                error=f"tool loop exceeded {max_rounds} rounds",
                error_code="TOOL_LOOP_OVERFLOW",
            )
        except Exception as e:
            logger.exception("LLMAgent[%s] execute failed", self.agent_id)
            return TaskResult(success=False, error=str(e), error_code="LLM_EXEC_ERROR")
        finally:
            if self._status == AgentStatus.RUNNING:
                self._status = AgentStatus.READY

    # ── Agent 间协作 ──────────────────────────────────────

    async def handle_message(self, message: Message) -> Optional[Message]:
        """处理来自其他 Agent 的消息。

        扩展基类：支持 ``task`` 与 ``delegate`` 两种类型，
        均转发到 :meth:`execute` 并以结果回信。
        """
        if message.type in ("task", "delegate"):
            # 上下文按消息独立构造：runner 复用同一 Agent 实例处理多个请求，
            # 沿用上次 execute 的上下文会把上一请求的会话标识与元数据带进
            # 本轮（跨请求串话）。会话标识随消息携带，缺省即无会话。
            meta = dict(message.metadata or {})
            ctx = AgentContext(
                agent_id=self.agent_id,
                session_id=meta.get("session_id"),
                metadata=meta,
            )
            result = await self.execute(message.content, ctx)
            return Message(
                message_type="result",
                content=result,
                sender=self.agent_id,
                receiver=message.sender,
            )
        return None

    # ── 内部辅助 ──────────────────────────────────────────

    def _contract_model(self, key: str) -> str:
        """契约 ``models.<key>`` 模型名解析（部署级覆盖 > 契约 > 客户端缺省）。

        环境变量 ``AIRY_AGENT_MODEL`` 覆盖一切（部署级强制单模型）；契约
        保持 provider 中立（不写死厂商模型名），缺省回落客户端 default
        （SSoT model.yaml 经 core 解析）。
        """
        env_model = os.environ.get("AIRY_AGENT_MODEL", "").strip()
        if env_model:
            return env_model
        models = self.contract.get("models") or {}
        return models.get(key) or getattr(self.llm, "default_model", "")

    def _model_system1(self) -> str:
        """契约 ``models.system1`` (t1-f 快思考)。"""
        return self._contract_model("system1")

    def _select_model(self, input_data: Any, context: Optional[AgentContext] = None) -> str:
        """按任务类型与复杂度选择思考模型（双思考分级）：

        - 分级由 :func:`orchestration.core.tier.pick_tier` 产出：显式
          ``metadata.complexity``/``task_type`` 优先，其余按动作词、改码
          引用、代码围栏、多步标记与工具需求计分，长度只是弱特征；
        - t1f → system1（快思考，省 token），t2 → system2（深度思考）。

        部署级 env ``AIRY_AGENT_MODEL`` 覆盖一切（见 :meth:`_contract_model`）。
        """
        text = self._stringify_input(input_data)
        meta = getattr(context, "metadata", None) if context is not None else None
        tier = pick_tier(text, meta)
        logger.debug(
            "LLMAgent[%s] tier=%s chars=%d", self.agent_id, tier, len(text)
        )
        return self._model_system2() if tier == TIER_DEEP else self._model_system1()

    def _model_system2(self) -> str:
        """契约 ``models.system2`` (t2 主思考)。"""
        return self._contract_model("system2")

    def _default_system_prompt(self) -> str:
        role = self.contract.get("role", "assistant")
        desc = self.contract.get("description", "")
        name = self.contract.get("agent_name", self.agent_id)
        lines = [
            f"你是 {name}，担任 {role} 角色。",
        ]
        if desc:
            lines.append(f"职责: {desc}")
        lines.append("请清晰、准确、有条理地完成任务。")
        return "\n".join(lines)

    @staticmethod
    def _stringify_input(input_data: Any) -> str:
        if isinstance(input_data, str):
            return input_data
        if isinstance(input_data, dict):
            # 若是 {"task": "..."} 形式，直接取 task
            if "task" in input_data and isinstance(input_data["task"], str):
                return input_data["task"]
            return json.dumps(input_data, ensure_ascii=False, default=str)
        return str(input_data)


__all__ = [
    "LLMAgent",
    "TOOL_ROUNDS_DEFAULT",
    "TOOL_ROUNDS_MAX",
    "DEFAULT_TOOL_FAIL_LIMIT",
]
