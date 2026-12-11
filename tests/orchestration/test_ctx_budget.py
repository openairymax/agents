# Copyright (c) 2026 SPHARX. All Rights Reserved.
"""S-P0-04：model.yaml 的 ``context_window`` 必须成为运行期输入预算。

历史缺口是该键只被 ``llm_cfg`` 解析、无人消费，多轮工具回路把历史
全量重放给上游，超窗请求只能等厂商 400。现由 ``model_context_window``
读配置、``prompt_budget``/``trim_messages`` 兑现，判定与常量对齐
``agentrt/daemons/llm_d/src/rpc/input_trim.c``。

用例以 ``AIRY_HOME/config/model.yaml``（安装面第一候选）构造配置，
断言配置项到运行期预算的映射关系，不依赖源码树里的真实 model.yaml。
"""

from __future__ import annotations

import pytest

from orchestration.core.ctx_budget import (
    CTX_RESERVE_DEFAULT,
    CTX_SAFETY_TOKENS,
    msg_tokens,
    prompt_budget,
    text_tokens,
    trim_messages,
)
from orchestration.core.llm_cfg import model_context_window

YAML = """\
models:
  - name: localtest
    model_id: test-ctx-8k
    mode: local
    base_url: http://127.0.0.1:11434/v1
    context_window: 8k
    tool_rounds: 4
  - name: tiny
    model_id: test-ctx-tiny
    api_key_env: TEST_KEY
    context_window: 600
  - name: broken
    model_id: test-ctx-bad
    api_key_env: TEST_KEY
    context_window: not-a-size
"""


@pytest.fixture()
def model_home(tmp_path, monkeypatch):
    """把 AIRY_HOME 指向只含本用例 model.yaml 的临时安装面。"""
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "model.yaml").write_text(YAML, encoding="utf-8")
    monkeypatch.setenv("AIRY_HOME", str(tmp_path))
    monkeypatch.delenv("AIRY_LLM_INPUT_BUDGET_TOKENS", raising=False)
    monkeypatch.delenv("AIRY_LLM_INPUT_KEEP_ROUNDS", raising=False)
    monkeypatch.delenv("AIRY_MODEL_CONFIG", raising=False)
    monkeypatch.delenv("AIRYMAXHUB_ROOT", raising=False)
    return tmp_path


class TestWindowParse:
    """配置标量解析：k/m 后缀与非法值。"""

    def test_suffixes(self, model_home):
        assert model_context_window("test-ctx-8k") == 8192

    def test_plain_number(self, model_home, tmp_path):
        cfg = tmp_path / "config" / "model.yaml"
        cfg.write_text(
            "models:\n  - name: p\n    model_id: test-ctx-plain\n"
            "    api_key_env: K\n    context_window: 131072\n",
            encoding="utf-8",
        )
        assert model_context_window("test-ctx-plain") == 131072

    def test_illegal_or_missing_is_zero(self, model_home):
        assert model_context_window("test-ctx-bad") == 0
        assert model_context_window("no-such-model") == 0


class TestBudget:
    """预算换算与 C 侧同口径。"""

    def test_window_minus_reserve_and_safety(self, model_home):
        assert prompt_budget("test-ctx-8k") == (
            8192 - CTX_RESERVE_DEFAULT - CTX_SAFETY_TOKENS
        )

    def test_unknown_window_never_invents_limit(self, model_home):
        assert prompt_budget("no-such-model") == 0

    def test_tiny_window_keeps_half(self, model_home):
        """窗口小于预留+余量时给一半，预算不归零。"""
        assert prompt_budget("test-ctx-tiny") == 300

    def test_env_override_wins(self, model_home, monkeypatch):
        monkeypatch.setenv("AIRY_LLM_INPUT_BUDGET_TOKENS", "1234")
        assert prompt_budget("test-ctx-8k") == 1234


class TestTrim:
    """裁剪顺序与边界：system 不丢、工具配对不断、预算内不改动。"""

    SYS = {"role": "system", "content": "contract " * 20}

    def _history(self, n: int, width: int = 400) -> list:
        msgs = []
        for i in range(n):
            msgs.append({"role": "user", "content": f"u{i} " + "x" * width})
            msgs.append({"role": "assistant", "content": f"a{i} " + "y" * width})
        return msgs

    def test_within_budget_returns_same_object(self):
        msgs = [self.SYS] + self._history(1, 10)
        assert trim_messages(msgs, 10 ** 6) is msgs

    def test_unknown_budget_is_noop(self):
        msgs = [self.SYS] + self._history(20)
        assert trim_messages(msgs, 0) is msgs

    def test_system_and_tail_survive(self):
        msgs = [self.SYS] + self._history(20)
        out = trim_messages(msgs, 1200, min_keep=2)
        assert out[0] is self.SYS
        assert out[-1] is msgs[-1]
        assert len(out) < len(msgs)

    def test_trimmed_head_is_not_tool_result(self):
        msgs = [self.SYS]
        for _ in range(6):
            msgs.append({"role": "user", "content": "u" * 400})
            msgs.append({"role": "assistant", "content": "a" * 400})
        for i in range(4):
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"c{i}",
                            "type": "function",
                            "function": {"name": "noop", "arguments": "{}"},
                        }
                    ],
                }
            )
            msgs.append({"role": "tool", "content": "z" * 400})
        out = trim_messages(msgs, 700, min_keep=1)
        assert out[0] is self.SYS
        assert out[1]["role"] == "user"
        assert len(out) < len(msgs)

    def test_token_estimate_does_not_underprice_cjk(self):
        """中文按 1 token/字，不按字节/4 低估。"""
        assert text_tokens("中" * 100) >= 100
        assert text_tokens("a" * 400) == 100
        assert msg_tokens({"role": "user", "content": "中" * 10}) >= 10


class TestAgentConsumesBudget:
    """端到端：执行体按配置预算裁剪历史，而非全量重放。"""

    def test_execute_trims_history(self, model_home):
        import asyncio

        from orchestration.agents.llm import LLMAgent
        from orchestration.core.agent import AgentContext

        captured = []

        class EchoLLM:
            default_model = "test-ctx-8k"

            async def chat(self, messages, model=None, tools=None, **kw):
                captured.append(list(messages))
                return {
                    "choices": [
                        {"message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}
                    ],
                    "usage": {"total_tokens": 1},
                }

        history = []
        for i in range(40):
            history.append({"role": "user", "content": f"u{i} " + "x" * 800})
            history.append({"role": "assistant", "content": f"a{i} " + "y" * 800})
        agent = LLMAgent(
            {"agent_id": "ctx-agent", "models": {"system1": "test-ctx-8k"}},
            llm=EchoLLM(),
        )
        ctx = AgentContext("ctx-agent")
        ctx.history = history
        result = asyncio.run(agent.execute("继续", ctx))

        assert result.success
        sent = captured[0]
        assert sent[0]["role"] == "system"
        assert len(sent) < len(history) + 2
        assert sent[-1]["content"] == "继续"
