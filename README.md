# 🤖 ABC Retail — Enterprise Multi-Agent Customer Support

> **A production-inspired Agentic AI reference implementation for enterprise customer support — combining supervisor orchestration, specialist agents, conversational memory, dynamic planning, Agentic RAG, tool execution, evaluation, guardrails, and Human-in-the-Loop controls.**

🌐 **Live Application:**  
https://agentic-ai-customer-support.streamlit.app/

---

## 🚀 Enterprise Agentic AI in Action

![ABC Retail Multi-Agent Customer Support](Screenshot%202026-08-15%20221424.png)
### Why this is more than a chatbot

ABC Retail is designed as an **agentic workflow**, not a conventional
question-answering chatbot.

Instead of sending every request directly to one LLM, the system:

**understands the customer goal → creates an operational plan → delegates work to specialist agents → retrieves enterprise knowledge → invokes business tools → evaluates results → enforces transaction guardrails → returns a grounded response.**

The architecture demonstrates several capabilities expected in modern
enterprise Agentic AI systems:

| Enterprise AI Capability | Implementation in ABC Retail |
|---|---|
| 🧠 **Agent Orchestration** | Supervisor dynamically coordinates specialist agents |
| 📦 **Tool-Using Agents** | Order Agent accesses order and delivery tools |
| 📚 **Agentic RAG** | Policy Agent retrieves enterprise refund, shipping and replacement policies |
| 🧠 **Conversation Memory** | Follow-up requests such as “Can I get a refund for it?” resolve prior context |
| 🗺️ **Dynamic Planning** | Supervisor generates task-specific operational plans |
| 🤝 **Multi-Agent Delegation** | Different domains are owned by dedicated specialist agents |
| 🎯 **Goal Tracking** | Workflow progress is tracked until completion or safe pause |
| 🛡️ **Guardrails** | Transaction rules restrict autonomous refund execution |
| 👤 **Human-in-the-Loop** | High-value refunds stop at a mandatory human-approval boundary |
| ✅ **Evaluation** | Every workflow is checked for grounding, goal completion and safe execution |
| 🔎 **Execution Trace** | Agent selection, delegation and results are exposed for observability |

---

## 🏗️ Architecture

The application follows a **Supervisor / Manager multi-agent pattern**.

```text
                         👤 CUSTOMER
                              │
                              ▼
                       🧠 SUPERVISOR
                 Intent + Goal + Planning
                              │
               ┌──────────────┼──────────────┐
               │              │              │
               ▼              ▼              ▼
        📦 ORDER AGENT  📚 POLICY AGENT  💰 REFUND AGENT
               │              │              │
               ▼              ▼              ▼
          Order Tools      Agentic RAG     Refund Tool
               │              │              │
               └──────────────┼──────────────┘
                              ▼
                        🎯 GOAL STATE
                              │
                              ▼
                        🛡️ GUARDRAILS
                              │
                    High-risk transaction?
                       /              \
                     No                Yes
                     │                  │
                     ▼                  ▼
               Continue         👤 HUMAN APPROVAL
                     \                  /
                      └────────┬───────┘
                               ▼
                        ✅ EVALUATOR
                               │
                               ▼
                       💬 FINAL RESPONSE
