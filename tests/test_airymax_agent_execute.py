#!/usr/bin/env python
# SPDX-FileCopyrightText: 2025-2026 SPHARX Ltd.
# SPDX-License-Identifier: AGPL-3.0-or-later OR Apache-2.0

# -*- coding: utf-8 -*-
"""``AirymaxAgent.execute`` fail-closed 持久化行为测试套件。

覆盖 ``airymax_agents/base.py`` 中：
- ``execute()`` 在 ``syscall_proxy`` 非 None 时调用 ``_persist_input`` /
  ``_persist_result``；为 None 时跳过
- ``_persist_input`` / ``_persist_result`` 调用 ``syscall_proxy.memory_write``，
  传入 JSON payload + metadata
- 持久化失败即任务失败（fail-closed），异常上抛不静默降级
- metadata 含 agent_id / task_id / role / phase 字段
- 契约与系统提示词从子类目录自动加载
- ``get_agent`` 工厂与 ``AGENT_REGISTRY`` 行为

对齐 ``airymax-agent-standard.md`` §5.2
持久化协议与 §10 验证清单 "AirymaxAgent.execute 持久化行为有测试覆盖"。
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from airymax_agents import (
    AGENT_REGISTRY,
    ArchitectAgent,
    CodingAgent,
    ProductManagerAgent,
    get_agent,
)
from airymax_agents.base import AirymaxAgent
from orchestration.core.agent import TaskResult


# ── 辅助上下文管理器 ──────────────────────────────────────


class _MockParentExecute:
    """上下文管理器：mock 父类 ``LLMAgent.execute`` 返回固定 TaskResult。

    避免 LLM 真实调用，使测试聚焦于持久化逻辑。
    """

    def __init__(self, result=None):
        self.result = result or TaskResult(success=True, output="mock-llm-output")
        self._patch = None

    def __enter__(self):
        self._patch = patch(
            "airymax_agents.base.LLMAgent.execute",
            new=AsyncMock(return_value=self.result),
        )
        self.mock = self._patch.__enter__()
        return self.mock

    def __exit__(self, *exc):
        if self._patch is not None:
            self._patch.__exit__(*exc)


# ── execute() 持久化调度 ─────────────────────────────────


@pytest.mark.asyncio
async def test_execute_calls_persist_input_and_result(
    mock_llm, mock_syscall_proxy, agent_context
):
    """syscall_proxy 非 None 时，execute() 应调用 _persist_input 与 _persist_result。"""
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=mock_syscall_proxy)
    with _MockParentExecute(), \
         patch.object(agent, "_persist_input", new=AsyncMock()) as spy_in, \
         patch.object(agent, "_persist_result", new=AsyncMock()) as spy_out:
        await agent.execute("input data", agent_context)
    spy_in.assert_awaited_once()
    spy_out.assert_awaited_once()


@pytest.mark.asyncio
async def test_execute_skips_persistence_when_syscall_proxy_is_none(
    mock_llm, agent_context
):
    """syscall_proxy=None 时，execute() 不调用 _persist_input / _persist_result。"""
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=None)
    with _MockParentExecute(), \
         patch.object(agent, "_persist_input", new=AsyncMock()) as spy_in, \
         patch.object(agent, "_persist_result", new=AsyncMock()) as spy_out:
        await agent.execute("input data", agent_context)
    spy_in.assert_not_awaited()
    spy_out.assert_not_awaited()


# ── _persist_input / _persist_result 调用 memory_write ──


@pytest.mark.asyncio
async def test_persist_input_calls_memory_write(
    mock_llm, mock_syscall_proxy, agent_context
):
    """_persist_input 应调用 syscall_proxy.memory_write，传入 bytes payload + metadata。"""
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=mock_syscall_proxy)
    await agent._persist_input("test input", agent_context)
    mock_syscall_proxy.memory_write.assert_called_once()
    args = mock_syscall_proxy.memory_write.call_args.args
    assert isinstance(args[0], bytes)  # payload
    assert isinstance(args[1], str)    # metadata JSON string
    payload = json.loads(args[0])
    assert payload["phase"] == "input"
    assert payload["input"] == "test input"


@pytest.mark.asyncio
async def test_persist_result_calls_memory_write(
    mock_llm, mock_syscall_proxy, agent_context
):
    """_persist_result 应调用 syscall_proxy.memory_write，传入 bytes payload + metadata。"""
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=mock_syscall_proxy)
    result = TaskResult(success=True, output="done")
    await agent._persist_result(result, agent_context)
    mock_syscall_proxy.memory_write.assert_called_once()
    args = mock_syscall_proxy.memory_write.call_args.args
    assert isinstance(args[0], bytes)
    assert isinstance(args[1], str)
    payload = json.loads(args[0])
    assert payload["phase"] == "output"
    assert payload["success"] is True
    assert payload["output"] == "done"


# ── fail-closed：持久化失败上抛 ─────────────────────────


@pytest.mark.asyncio
async def test_persist_input_failure_raises(mock_llm, agent_context):
    """memory_write 抛异常时，_persist_input 上抛，不静默降级。"""
    proxy = MagicMock()
    proxy.memory_write.side_effect = Exception("daemon unreachable")
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=proxy)
    with pytest.raises(Exception, match="daemon unreachable"):
        await agent._persist_input("input", agent_context)
    assert proxy.memory_write.call_count == 1


@pytest.mark.asyncio
async def test_persist_result_failure_raises(mock_llm, agent_context):
    """memory_write 抛异常时，_persist_result 上抛，不静默降级。"""
    proxy = MagicMock()
    proxy.memory_write.side_effect = Exception("daemon unreachable")
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=proxy)
    result = TaskResult(success=True, output="ok")
    with pytest.raises(Exception, match="daemon unreachable"):
        await agent._persist_result(result, agent_context)
    assert proxy.memory_write.call_count == 1


@pytest.mark.asyncio
async def test_execute_fails_on_persistence_failure(mock_llm, agent_context):
    """持久化失败时，execute() 以异常终止本次任务（fail-closed）。"""
    proxy = MagicMock()
    proxy.memory_write.side_effect = Exception("daemon down")
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=proxy)
    expected = TaskResult(success=True, output="llm-result-text")
    with _MockParentExecute(result=expected):
        with pytest.raises(Exception, match="daemon down"):
            await agent.execute("input", agent_context)
    # 持久化至少被尝试过（input 阶段）
    assert proxy.memory_write.call_count >= 1


# ── metadata 字段验证 ────────────────────────────────────


@pytest.mark.asyncio
async def test_persist_input_metadata_contains_agent_id_task_id_role_phase(
    mock_llm, mock_syscall_proxy
):
    """_persist_input 的 metadata 含 agent_id/task_id/role/phase=input。"""
    ctx = SimpleNamespace(agent_id="pm-001", task_id="task-42")
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=mock_syscall_proxy)
    await agent._persist_input("input data", ctx)
    args = mock_syscall_proxy.memory_write.call_args.args
    metadata = json.loads(args[1])
    assert metadata["agent_id"] == "pm-001"
    assert metadata["task_id"] == "task-42"
    assert metadata["role"] == "product_manager"
    assert metadata["phase"] == "input"


@pytest.mark.asyncio
async def test_persist_result_metadata_contains_phase_output(
    mock_llm, mock_syscall_proxy
):
    """_persist_result 的 metadata 含 phase=output。"""
    ctx = SimpleNamespace(agent_id="pm-001", task_id="task-42")
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=mock_syscall_proxy)
    result = TaskResult(success=True, output="done")
    await agent._persist_result(result, ctx)
    args = mock_syscall_proxy.memory_write.call_args.args
    metadata = json.loads(args[1])
    assert metadata["phase"] == "output"
    assert metadata["agent_id"] == "pm-001"
    assert metadata["role"] == "product_manager"


# ── 契约与提示词自动装配 ─────────────────────────────────


def test_airymax_agent_loads_contract_from_subclass_dir(mock_llm):
    """ProductManagerAgent 从子类目录加载 contract.json (agent_id=product_manager_v1)。"""
    agent = ProductManagerAgent(llm=mock_llm)
    assert agent.agent_id == "product_manager_v1"
    assert agent.contract["role"] == "product_manager"


def test_airymax_agent_loads_system_prompt(mock_llm):
    """ProductManagerAgent 从 prompts/system.md 加载非空系统提示词。"""
    agent = ProductManagerAgent(llm=mock_llm)
    assert agent.system_prompt
    assert len(agent.system_prompt) > 0


# ── get_agent 工厂与注册表 ───────────────────────────────


def test_get_agent_returns_correct_class(mock_llm):
    """get_agent('architect') 返回 ArchitectAgent 实例。"""
    agent = get_agent("architect", llm=mock_llm)
    assert isinstance(agent, ArchitectAgent)
    assert isinstance(agent, AirymaxAgent)
    assert agent.agent_id == "architect_v1"


def test_get_agent_rejects_unknown_role(mock_llm):
    """未知 role 必须显式失败，不得静默当成 coding 执行（S-P1-15）。"""
    with pytest.raises(ValueError, match="unknown agent role"):
        get_agent("unknown_role", llm=mock_llm)


def test_get_agent_binds_alias(mock_llm):
    """已登记别名仍绑定到具体执行体（策略 → 机制）。"""
    agent = get_agent("creator", llm=mock_llm)
    assert isinstance(agent, CodingAgent)


def test_agent_registry_has_eleven_roles():
    """AGENT_REGISTRY 含 11 个 role 条目。"""
    assert len(AGENT_REGISTRY) == 11
    expected_roles = {
        "product_manager", "architect", "backend",
        "frontend", "devops", "security", "tester", "coding",
        "data_engineer", "reviewer", "analyst",
    }
    assert set(AGENT_REGISTRY.keys()) == expected_roles


# ── 内置工具注册（tool_d 接线） ─────────────────────────


BUILTIN_TOOL_IDS = (
    "fs_read",
    "fs_write",
    "fs_list",
    "shell_run",
    "web_fetch",
    "fs_glob",
    "fs_grep",
    "fs_edit",
    "fs_delete",
    "web_search",
)


def test_builtin_tools_registered_when_syscall_proxy_provided(
    mock_llm, mock_syscall_proxy
):
    """注入 syscall_proxy 时，目录中可用工具应注册为 function-calling 工具。"""
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=mock_syscall_proxy)
    for tool_id in BUILTIN_TOOL_IDS:
        assert agent.get_tool(tool_id) is not None, f"{tool_id} not registered"
        assert tool_id in agent._tool_schemas, f"{tool_id} schema missing"
        assert "parameters" in agent._tool_schemas[tool_id]


def test_no_tool_without_syscall_proxy(mock_llm):
    """syscall_proxy=None 时不下发任何工具：能力清单 = 实际可执行集合。"""
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=None)
    assert agent.get_tool("fs_read") is None
    assert agent._tool_schemas == {}
    assert agent.degraded == ["syscall_proxy"]


def test_catalog_unreachable_degrades(mock_llm, mock_syscall_proxy):
    """目录拉取失败时不暴露任何工具，并显式记录 tool_catalog 降级信号。"""
    mock_syscall_proxy.tool_list.side_effect = RuntimeError("tool_d down")
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=mock_syscall_proxy)
    assert agent._tool_schemas == {}
    assert "tool_catalog" in agent.degraded


def test_catalog_unavailable_and_bad_schema_withheld(mock_llm, mock_syscall_proxy):
    """不可用条目与缺少 input_schema 的条目不得进入模型清单。"""
    mock_syscall_proxy.tool_list.return_value = [
        {"id": "fs_read", "description": "ok", "available": True,
         "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                          "required": ["path"]}},
        {"id": "priv_exec", "description": "denied", "available": False,
         "denied_reason": "acl", "input_schema": {"type": "object"}},
        {"id": "broken", "description": "no schema", "available": True},
    ]
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=mock_syscall_proxy)
    assert set(agent._tool_schemas) == {"fs_read"}
    assert "tool_catalog_empty" not in agent.degraded


def test_no_static_schema_table():
    """S-P1-15：策略侧不得再维护平行静态 schema 表（唯一来源为 tool_d 目录）。"""
    from airymax_agents import base

    assert not hasattr(base, "BUILTIN_TOOL_SCHEMAS")


def test_catalog_ids_pass_through_without_whitelist(mock_llm, mock_syscall_proxy):
    """目录新增工具（git_*/maths_*/priv_exec/未来 id）原样进入模型清单。"""
    ids = ("git_exec", "git_diff", "maths_eval", "tool_create", "priv_exec",
           "future_tool")
    mock_syscall_proxy.tool_list.return_value = [
        {"id": tool_id, "description": tool_id, "available": True,
         "input_schema": {"type": "object", "properties": {}}}
        for tool_id in ids
    ]
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=mock_syscall_proxy)
    assert set(agent._tool_schemas) == set(ids)
    assert set(agent._tools) == set(ids)


@pytest.mark.asyncio
async def test_builtin_tool_dispatcher_calls_tool_execute(
    mock_llm, mock_syscall_proxy
):
    """dispatch 应调用 syscall_proxy.tool_execute 并返回其结果。"""
    mock_syscall_proxy.tool_execute.return_value = {
        "success": True, "output": "file content", "error": "", "exit_code": 0,
    }
    agent = ProductManagerAgent(llm=mock_llm, syscall_proxy=mock_syscall_proxy)
    dispatcher = agent.get_tool("fs_read")
    result = dispatcher({"path": "/tmp/a.txt"})
    mock_syscall_proxy.tool_execute.assert_called_once_with(
        "fs_read", {"path": "/tmp/a.txt"}, agent.agent_id
    )
    assert result["output"] == "file content"


# ── C-2 角色词汇表 SSoT：runner 限权归一化 ───────────────────


def test_canonical_role_local_fallback():
    """本地路径：具体角色恒等、别名归一化、未知角色显式报错。"""
    from airymax_agents import runner

    assert runner._canonical_role("coding") == "coding"
    assert runner._canonical_role("validator") == "tester"
    assert runner._canonical_role("verifier") == "tester"
    assert runner._canonical_role("executor") == "devops"
    assert runner._canonical_role("retriever") == "architect"
    assert runner._canonical_role("summarizer") == "product_manager"
    with pytest.raises(ValueError, match="unknown agent role"):
        runner._canonical_role("no-such-role")


def test_apply_role_tool_limits_normalizes_alias():
    """抽象别名直传必须命中只读隔离（validator/verifier 漏网回归）。"""
    from airymax_agents import runner

    agent = SimpleNamespace(_tools={"fs_read": 1, "fs_write": 1, "shell_run": 1},
                            _tool_schemas={"fs_read": {}, "fs_write": {}, "shell_run": {}})
    runner._apply_role_tool_limits(agent, "validator")
    assert "fs_write" not in agent._tools
    assert "shell_run" not in agent._tool_schemas
    assert "fs_read" in agent._tools

    agent_rw = SimpleNamespace(_tools={"fs_write": 1}, _tool_schemas={})
    runner._apply_role_tool_limits(agent_rw, "coding")
    assert "fs_write" in agent_rw._tools


def test_load_role_vocab_remote_overrides(monkeypatch):
    """A-IPC 词汇加载成功时覆盖本地判定；失败时保持本地回退。"""
    from airymax_agents import runner

    remote = {
        "fallback": "coding",
        "roles": ["tester", "reviewer", "coding"],
        "aliases": [{"alias": "validator", "role": "tester"}],
        "readonly": ["tester"],
    }
    proxy = SimpleNamespace(agent_vocab=lambda: remote)
    runner._load_role_vocab(proxy)
    assert runner._ROLE_VOCAB == remote
    assert runner._canonical_role("validator") == "tester"
    assert runner._readonly_roles() == frozenset({"tester"})

    class _Boom:
        def agent_vocab(self):
            raise RuntimeError("down")

    runner._load_role_vocab(_Boom())
    assert runner._ROLE_VOCAB == remote  # 失败保留远端态；无远端态时本地回退

    runner._ROLE_VOCAB = None
    assert runner._canonical_role("validator") == "tester"
    assert "reviewer" in runner._readonly_roles()
