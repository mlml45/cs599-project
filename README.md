# TradingAgents — 基于 Agentic AI 的多智能体股票分析与投资决策系统

## 项目简介

TradingAgents 是一个基于多智能体协作的智能股票分析与投资决策系统。系统通过编排多个专业化 AI Agent（分析师、交易员、风控经理、组合优化器等），实现对 A 股和美股的全面分析、交易决策和组合管理，帮助投资者做出更科学、更理性的投资决策。

## 方向

方向一：Agentic AI 原生开发 — 多智能体协作系统

## 技术栈

- **AI IDE**: Trae CN
- **LLM**: DeepSeek API / 智谱 API (GLM-4.5) / OpenAI API
- **Agent 框架**: LangGraph / LangChain
- **前端**: HTML5 + JavaScript + Vue 3 (CDN)
- **后端**: Python (FastAPI) + WebSocket + SQLite
- **数据源**: Tushare (A股) / yfinance (美股) / Finnhub
- **深度学习**: PyTorch + PyTorch Geometric (GAT 图注意力网络)
- **容器**: Docker
- **协议**: Function Calling / SSE (Server-Sent Events)

## 目录结构

```
├── docs/                        # 项目文档
│   ├── CS599_大作业报告.pdf       # 最终报告（待生成）
│   └── architecture.md           # 架构说明
├── src/                          # 项目源代码
│   ├── tradingagents/            # 核心智能体框架
│   │   ├── agents/               # Agent 定义（分析师、交易员、风控等）
│   │   ├── dataflows/            # 数据采集与预处理
│   │   └── graph/                # LangGraph 多智能体编排图
│   ├── web/                      # Web 应用层
│   │   ├── api/                  # RESTful API 接口
│   │   ├── services/             # 业务逻辑（回测、组合优化、GAT 预测）
│   │   ├── multi_stock/          # 多股票组合投资模块
│   │   ├── export/               # 报告导出（PDF/Word/Excel）
│   │   ├── storage/              # 数据持久化（SQLite ORM）
│   │   └── static/               # 前端静态资源
│   ├── test_data/                # 测试用股票数据（A 股 + 美股 CSV）
│   ├── models/                   # GAT 预训练模型权重
│   └── main.py                   # 主入口
├── README.md                     # 项目入口文档
├── requirements.txt              # Python 依赖
├── .gitignore                    # Git 忽略规则
├── LICENSE                       # Apache 2.0 开源协议
├── run_web.bat                   # 启动 Web 服务（Windows）
└── stop_web.bat                  # 停止 Web 服务（Windows）
```

## 核心技术要素

本项目涵盖以下 Agentic AI 核心技术（6 项）：

1. **多智能体协作** — 多个专业化 Agent（基本面分析师、技术分析师、新闻分析师、情绪分析师、多方/空方辩手、交易员、风控经理）通过辩论和讨论机制协作决策
2. **状态管理与多步骤推理** — 基于 LangGraph 的状态机驱动流程，支持条件分支、循环辩论和反思机制
3. **工具使用 / Function Calling** — Agent 可调用股票数据查询、技术指标计算（stockstats）、新闻获取等外部工具
4. **记忆机制** — 对话窗口上下文管理 + 数据缓存机制 + 过往分析结果引用
5. **可观测性与评估** — 回测系统评估 Agent 决策质量，含完整绩效指标（夏普比率、最大回撤等）
6. **SDD 规格驱动开发** — 通过 Product Spec / Architecture Spec / API Spec 驱动开发

## 环境搭建

### 1. 依赖安装

```bash
pip install -r requirements.txt
```

### 2. 环境变量配置

复制 `.env.example` 为 `.env`（或直接在 `src/` 下创建 `.env`），填入 API Key（不硬编码）：

```
DEEPSEEK_API_KEY=your_deepseek_api_key
ZHIPUAI_API_KEY=your_zhipu_api_key
OPENAI_API_KEY=your_openai_api_key
FINNHUB_API_KEY=your_finnhub_api_key
TUSHARE_TOKEN=your_tushare_token
```

### 3. 启动步骤

```bash
# Windows
run_web.bat

# 或手动启动
cd src
python main.py --web --host 127.0.0.1 --port 8000 --no-browser

# 访问 http://127.0.0.1:8000
```

## 项目状态

- [√] Proposal — 设计文档、架构图、Spec 初稿
- [√] MVP — 核心多智能体分析闭环、Web 界面、单股/多股分析
- [√] Final — GAT 组合优化、回测系统、报告导出、完整功能

## 致谢

- 基础框架参考 [TradingAgents](https://github.com/AgenTradingAgents/TradingAgents) 开源项目
- Agent 框架基于 [LangGraph](https://github.com/langchain-ai/langgraph)
- 图注意力网络 (GAT) 基于 [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
