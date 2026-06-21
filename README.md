# Agentic AI Solutions with Microsoft Phi SLMs
## Step-by-Step Guide

### Project Structure
```
Phi-Agentic/
├── 01_basic_inference.py         # Step 1: Run Phi locally or via API
├── 02_function_calling_agent.py  # Step 2: Tool-use / agentic behavior
├── 03_sme_rag_agent.py           # Step 3: SME knowledge + RAG
├── 04_multi_agent_pipeline.py    # Step 4: Multi-agent orchestration
├── 05_azure_foundry_deploy.py    # Step 5: Deploy to Azure AI Foundry
├── config.env.example            # API keys template
└── README.md
```

### Prerequisites
- Python 3.10+
- Azure AI Foundry account (for cloud inference) OR local GPU (for local inference)
- HuggingFace account (for model download)

### Quick Start
1. Copy `config.env.example` to `.env` and fill in your keys
2. Run scripts in order: 01 → 02 → 03 → 04 → 05
