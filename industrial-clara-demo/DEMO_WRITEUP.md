## Industrial CLARA — Edge AI for EV Battery Manufacturing

A fully offline AI workforce companion running on **Foundry Local**, built for airgapped gigafactory environments where cloud AI isn't an option.

**What does it do?**
Operators interact with Industrial CLARA using natural language to look up SOPs, generate shift handovers, control machines, and query production metrics. Everything runs locally — no data leaves the plant.

**What's under the hood?**
- Multi-agent orchestration (LangGraph) with intent-based routing across 4 specialised agents
- RAG pipeline over battery manufacturing SOPs (FAISS + sentence-transformers)
- LLM tool-calling for real-time machine control and telemetry
- 3D factory visualisation with live state context sent to the AI
- Powered by Foundry Local (Qwen 2.5, fully offline inference)

**Why it matters for our customers?**
- **Data sovereignty** — manufacturing IP never leaves the factory floor
- **Zero-latency** — no network dependency, sub-second responses
- **Workforce augmentation** — SOPs, handovers, and operational guidance on demand
- **Faster onboarding** — new operators get step-by-step guidance without waiting for a supervisor
- **Regulatory compliance** — every query and response is logged with SOP version traceability
- **Operational continuity** — AI remains fully functional during network outages or connectivity loss
- **Repeatable across verticals** — the same architecture applies to pharma, automotive, semiconductor, or any regulated manufacturing environment with restricted connectivity

Live demo and repo available on request. One-script setup (`setup.ps1`) bootstraps everything end-to-end.

*— Ashish Arora · Powered by Foundry Local*
