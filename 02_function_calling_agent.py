"""
STEP 2: Function Calling / Tool-Use Agent
==========================================
Phi-3.5-mini and Phi-4 support function calling (tool use).
This is the foundation of agentic behavior — the model decides
WHICH tool to call and with WHAT arguments.

Pattern:
  User Query → Phi decides tool → Execute tool → Feed result back → Final answer

Tools defined here (SME-oriented examples):
  1. search_knowledge_base(query)    — searches internal docs/SME knowledge
  2. get_project_status(project_id)  — checks project tracker
  3. calculate_roi(investment, gain)  — business ROI calculator

Run: python 02_function_calling_agent.py
"""

import os
import json
from dotenv import load_dotenv

load_dotenv(".env")

# ──────────────────────────────────────────────
# TOOL DEFINITIONS (JSON Schema for Phi)
# ──────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search internal SME knowledge base for technical documents, best practices, or domain expertise.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query to find relevant knowledge"
                    },
                    "domain": {
                        "type": "string",
                        "enum": ["cloud", "data", "security", "AI", "general"],
                        "description": "Domain to search in"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_project_status",
            "description": "Get the current status, timeline, and blockers of a project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_id": {
                        "type": "string",
                        "description": "The project identifier"
                    }
                },
                "required": ["project_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_roi",
            "description": "Calculate Return on Investment for a proposed solution.",
            "parameters": {
                "type": "object",
                "properties": {
                    "investment": {"type": "number", "description": "Total investment in USD"},
                    "gain": {"type": "number", "description": "Expected gain/revenue in USD"},
                    "years": {"type": "integer", "description": "Time horizon in years", "default": 1}
                },
                "required": ["investment", "gain"]
            }
        }
    }
]


# ──────────────────────────────────────────────
# TOOL EXECUTOR (mock implementations)
# Replace these with real data sources
# ──────────────────────────────────────────────
def execute_tool(tool_name: str, arguments: dict) -> str:
    """Routes tool calls to actual implementations."""

    if tool_name == "search_knowledge_base":
        query = arguments.get("query", "")
        domain = arguments.get("domain", "general")
        # TODO: Replace with real vector search (Azure AI Search, FAISS, etc.)
        mock_results = {
            "cloud": f"Found 3 documents about '{query}': Azure Architecture Guide v2.1, Cloud Migration Best Practices, Cost Optimization Playbook",
            "AI": f"Found 2 SME notes on '{query}': Phi-4 Deployment Guide, Responsible AI Checklist for SLMs",
            "general": f"Found 5 knowledge base articles matching '{query}'"
        }
        return mock_results.get(domain, mock_results["general"])

    elif tool_name == "get_project_status":
        pid = arguments.get("project_id", "unknown")
        # TODO: Connect to Jira, Azure DevOps, etc.
        return json.dumps({
            "project_id": pid,
            "status": "In Progress",
            "completion": "65%",
            "blockers": ["Pending stakeholder sign-off on Phase 2"],
            "next_milestone": "UAT — July 15, 2026"
        })

    elif tool_name == "calculate_roi":
        inv = arguments["investment"]
        gain = arguments["gain"]
        years = arguments.get("years", 1)
        roi_pct = ((gain - inv) / inv) * 100
        annual_roi = roi_pct / years
        return json.dumps({
            "roi_percentage": round(roi_pct, 2),
            "annual_roi": round(annual_roi, 2),
            "net_gain": round(gain - inv, 2),
            "payback_months": round((inv / (gain / (years * 12))), 1)
        })

    return f"Tool '{tool_name}' not found."


# ──────────────────────────────────────────────
# AGENTIC LOOP
# ──────────────────────────────────────────────
def run_agent(user_query: str, max_steps: int = 5) -> str:
    """
    Agentic loop: Phi decides what tools to use,
    executes them, then synthesizes a final answer.
    """
    from openai import OpenAI

    client = OpenAI(
        base_url=os.environ["AZURE_AI_ENDPOINT"],
        api_key=os.environ["AZURE_AI_KEY"],
    )

    messages = [
        {"role": "system", "content": (
            "You are an expert AI assistant with access to company knowledge, "
            "project management, and business analysis tools. "
            "Use tools when needed to give accurate, data-driven answers."
        )},
        {"role": "user", "content": user_query},
    ]

    print(f"\n[User] {user_query}\n")

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=os.environ.get("PHI_MODEL_NAME", "Phi-4-mini-instruct"),
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=1024,
        )

        choice = response.choices[0]
        msg = choice.message

        # ── Final answer (no more tool calls) ──
        if choice.finish_reason == "stop" or not msg.tool_calls:
            print(f"[Agent Final Answer]\n{msg.content}")
            return msg.content

        # ── Process tool calls ──
        print(f"[Step {step+1}] Phi is calling tools...")
        messages.append({"role": "assistant", "tool_calls": [
            {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls
        ]})

        for tool_call in msg.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)

            print(f"  → Tool: {fn_name}({fn_args})")
            tool_result = execute_tool(fn_name, fn_args)
            print(f"  ← Result: {tool_result[:100]}...")

            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": tool_result})

    return "Max steps reached. Please refine your query."


# ──────────────────────────────────────────────
# DEMO QUERIES
# ──────────────────────────────────────────────
if __name__ == "__main__":
    queries = [
        # SME Knowledge search
        "What are the best practices for deploying AI models on Azure cloud?",

        # Project management
        "What is the current status of project PROJ-2024-AI and are there any blockers?",

        # Business analysis with ROI
        "We're investing $500,000 in an AI solution expected to generate $1.2M over 3 years. Is this worth it?",
    ]

    for q in queries[:1]:  # Run first query as demo
        print("=" * 60)
        result = run_agent(q)
        print("=" * 60)
