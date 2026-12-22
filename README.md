# Airymax Agents

Airymax 内置 Agent 执行体集合 — 11 个开箱即用、遵循
[智能体契约 Schema](shared/contracts/agent.schema.json)
的智能体，覆盖软件交付全链路。Python 实现位于 `airymax_agents/`，
Rust 实现位于 `airymax_agents_rs/`（当前为 `coding` 角色）。

> **双实现边界**：`airymax_agents/` 是 11 个角色的完整主实现；
> `airymax_agents_rs/` 是 `coding` 单角色的 Rust 试点实现，用于验证
> 跨语言契约与 FFI 链接，并非 Python 实现的替代或全量移植。两者共享
> `shared/contracts/agent.schema.json` 与能力定义，仅 `language`、
> `agent_id` 后缀与默认模型按实现不同；修改共享字段须两边同步。

## 设计原则

- **契约驱动**：每个 Agent 遵循 [`shared/contracts/agent.schema.json`](shared/contracts/agent.schema.json) 契约规范 v1.0.0（schema_version / agent_id / role / capabilities / models / required_permissions / cost_profile / trust_metrics），`contract.json` 是 Agent 与运行时之间的唯一可信接口
- **零样板**：`AirymaxAgent` 基类通过 `__module__` 自动定位子类源文件目录，自动装配契约与提示词，子类只需声明 `ROLE`
- **显式离线模式**：配置任一厂商 key（如 `OPENAI_API_KEY`，可选 `OPENAI_BASE_URL`）即走真实 LLM；无凭据时工厂抛错而非静默回落，仅显式设置 `AIRY_LLM_ALLOW_MOCK=1` 才启用 `MockLLMClient`（确定性响应，用于 CI 与本地开发）
- **分层清晰**：本包依赖同仓 `orchestration/`（LLMAgent、LLMClient 与 AgentContext 等核心抽象），不耦合 `manager` / `skills` / 运行时基础设施

## 包含的 Agent

| Role | 类 | 职责 |
|------|----|------|
| `product_manager` | `ProductManagerAgent` | 需求分析、PRD 撰写、用户故事拆解 |
| `architect` | `ArchitectAgent` | 系统架构设计、技术选型、架构评审 |
| `backend` | `BackendAgent` | API 设计、数据库实现、服务端逻辑 |
| `frontend` | `FrontendAgent` | UI 实现、组件设计、状态管理 |
| `devops` | `DevOpsAgent` | CI/CD 流水线、部署自动化、基础设施即代码 |
| `security` | `SecurityAgent` | 安全审计、漏洞扫描、威胁建模 |
| `tester` | `TesterAgent` | 测试用例生成、测试执行、覆盖率分析 |
| `coding` | `CodingAgent` | 代码生成、解释、重构（Python + Rust 双实现，均接入 LLM） |
| `data_engineer` | `DataEngineerAgent` | 数据处理、ETL 管道、数据建模 |
| `reviewer` | `ReviewerAgent` | 代码评审、最佳实践建议、重构建议 |
| `analyst` | `AnalystAgent` | 数据分析、趋势检测、可视化报告 |

> 运行时角色词汇的权威为机制核 `agentrt/commons/utils/cognition/agent_vocab.c`，
> 经 agent_d 的 `vocab` 方法（A-IPC）对外服务；Python 侧 `AGENT_REGISTRY` /
> `ROLE_ALIASES` 为策略运行时映射，`registry/agents.yaml` 为生态声明面，
> 三方由 `tests/test_vocab_consistency.py` 守卫锁定（coordinator / custom_template 仍为规划中）。

## 目录结构

```
agents/
├── README.md
├── airymax_agents/                # Python 实现（11 角色）
│   ├── __init__.py            # 统一导出 + get_agent() 工厂 + AGENT_REGISTRY（Python 角色映射）
│   ├── base.py                # AirymaxAgent 基类 (自动加载契约+提示词)
│   ├── product_manager/
│   │   ├── __init__.py
│   │   ├── agent.py            # ProductManagerAgent(AirymaxAgent)
│   │   ├── contract.json
│   │   └── prompts/system.md
│   ├── architect/...
│   ├── backend/...
│   ├── frontend/...
│   ├── devops/...
│   ├── security/...
│   ├── tester/...
│   ├── coding/                   # CodingAgent (Python)
│   ├── data_engineer/...
│   ├── reviewer/...
│   └── analyst/...
├── orchestration/                # 多智能体编排内核（v0.1.3，AirymaxAgent 基座）
│   ├── core/                     # Agent / Task / Tool / Storage / LLM 抽象
│   ├── agents/                   # LLMAgent 执行体基类
│   ├── strategies/               # 调度 / 规划策略
│   ├── protocols/                # 协议层：会话管理 + JSON-RPC / MCP handler
│   ├── utils/                    # 通用工具（异常 / 日志）
│   ├── config.yaml  run.sh  requirements.txt
│   └── README.md
├── airymax_agents_rs/             # Rust 实现（cargo workspace）
│   └── crates/
│       ├── agent-core/            # 核心 trait / LLM 客户端 / 错误类型
│       ├── agent-contract/        # contract.json 解析与校验
│       ├── agent-ffi/             # syscall FFI 绑定
│       └── coding_agent/          # Rust CodingAgent (LLM 驱动)
├── registry/
│   └── agents.yaml              # 执行体声明注册表（生态声明面）
├── shared/
│   └── contracts/
│       └── agent.schema.json    # 契约 JSON Schema（权威）
├── tests/                        # pytest 套件（含基准测试）
└── examples/
    └── run_pm.py              # 端到端示例
```

## 快速开始

### 前置条件

依赖同仓 `orchestration/` 包（LLMAgent、LLMClient 与 AgentContext 等核心抽象），需在 `PYTHONPATH` 上。

### 端到端示例

```bash
cd airymaxhub/ecosystem/agents
PYTHONPATH=. python3 examples/run_pm.py
```

设置 `OPENAI_API_KEY`（及可选 `OPENAI_BASE_URL`）后调用真实 LLM；
未配置凭据时需显式 `AIRY_LLM_ALLOW_MOCK=1` 才走 Mock 模式，
否则直接报错，不会以模板文本伪装模型响应。

### 在代码中使用

```python
import asyncio
from airymax_agents import get_agent
from orchestration.core.agent import AgentContext

async def main():
    agent = get_agent("product_manager")
    await agent.initialize()
    result = await agent.execute("写一份待办应用 PRD", AgentContext("pm-001"))
    print(result.output)
    await agent.shutdown()

asyncio.run(main())
```

### 多 Agent 协作

```python
from airymax_agents import get_agent
from orchestration.core.agent import AgentContext, Message

pm = get_agent("product_manager")
arch = get_agent("architect")
await pm.initialize()
await arch.initialize()

# PM 完成 PRD
prd = await pm.execute("电商应用 PRD", AgentContext("pm-001"))

# 将 PRD 委托给 Architect
msg = Message(message_type="delegate", content=prd.output, sender="pm-001", receiver="arch-001")
arch_reply = await arch.handle_message(msg)
```

## 契约规范

每个 Agent 的 `contract.json` 遵循 Airymax 智能体契约规范 v1.0.0：

- `schema_version`: 契约规范版本
- `agent_id`: 全局唯一标识 (`<role>_v1`，如 `product_manager_v1`)
- `role`: 角色分类
- `capabilities[]`: 能力列表 (含 input/output JSON Schema)
- `models`: 思考模型配置 (`system1` 快思考 + `system2` 主思考)
- `required_permissions[]`: 所需权限 (最小权限原则)
- `cost_profile`: 成本预估
- `trust_metrics`: 信任指标

## License

AGPL-3.0-or-later OR Apache-2.0

© 2025-2026 SPHARX Ltd. — Airymax Team
