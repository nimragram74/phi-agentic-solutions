"""
STEP 4: Multi-Agent Pipeline
==============================
Orchestrate multiple specialized Phi agents working together.

Architecture:
  User Query
      │
      ▼
  [Orchestrator Agent]  ← decides which specialist to involve
      │
  ┌───┴──────────────────────────────┐
  ▼           ▼                      ▼
[Research    [Business              [Tech
 Agent]       Analyst Agent]         Architect Agent]
  │                │                      │
  └────────────────┴──────────────────────┘
                   │
                   ▼
          [Synthesizer Agent]
                   │
                   ▼
            Final Response

Real-world SME use cases:
  - Solution pre-sales analysis (research + sizing + pricing)
  - RFP response generation (tech + commercial + delivery)
  - Risk assessment (security + compliance + architecture)

Run: python 04_multi_agent_pipeline.py
"""

import os
import json
import sys
from dataclasses import dataclass, field
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv(".env")
sys.stdout.reconfigure(line_buffering=True)  # flush every print immediately


# ──────────────────────────────────────────────
# BASE AGENT CLASS
# ──────────────────────────────────────────────
@dataclass
class AgentMessage:
    role: str        # "user", "assistant", "system"
    content: str
    agent_name: str = "unknown"


@dataclass
class AgentContext:
    """Shared context passed between agents."""
    original_query: str
    gathered_info: dict = field(default_factory=dict)
    messages: List[AgentMessage] = field(default_factory=list)


class PhiAgent:
    """Base agent powered by Phi SLM."""

    def __init__(self, name: str, role: str, expertise: str):
        self.name = name
        self.role = role
        self.expertise = expertise
        self._client = None

    def _get_client(self):
        if not self._client:
            from openai import OpenAI
            self._client = OpenAI(
                base_url=os.environ["AZURE_AI_ENDPOINT"],
                api_key=os.environ["AZURE_AI_KEY"],
            )
        return self._client

    def think(self, prompt: str, temperature: float = 0.7) -> str:
        """Core inference call."""
        client = self._get_client()
        response = client.chat.completions.create(
            model=os.environ.get("PHI_MODEL_NAME", "Phi-4-mini-instruct"),
            messages=[
                {"role": "system", "content": f"You are {self.name}. {self.role}\nExpertise: {self.expertise}"},
                {"role": "user", "content": prompt},
            ],
            max_tokens=800,
            temperature=temperature,
        )
        return response.choices[0].message.content

    def run(self, context: AgentContext) -> str:
        raise NotImplementedError("Subclasses must implement run()")


# ──────────────────────────────────────────────
# SPECIALIZED AGENTS
# ──────────────────────────────────────────────
class ResearchAgent(PhiAgent):
    """Researches and gathers information on the topic."""

    def __init__(self):
        super().__init__(
            name="Research Agent",
            role="You research topics thoroughly and present factual, well-organized information.",
            expertise="Market research, technology analysis, competitive intelligence, trend analysis"
        )

    def run(self, context: AgentContext) -> str:
        prompt = f"""Research the following topic and provide key facts, trends, and insights:

Topic: {context.original_query}

Provide:
1. Key facts and background
2. Current trends (2025-2026)
3. Major players / technologies involved
4. Relevant statistics or metrics
5. Potential challenges

Keep it concise (max 300 words)."""

        result = self.think(prompt, temperature=0.3)
        context.gathered_info["research"] = result
        print(f"[{self.name}] Research complete.")
        return result


class TechArchitectAgent(PhiAgent):
    """Proposes technical architecture and solutions."""

    def __init__(self):
        super().__init__(
            name="Tech Architect Agent",
            role="You design scalable, secure, and cost-effective technical architectures.",
            expertise="Azure cloud architecture, AI/ML systems, microservices, DevOps, security"
        )

    def run(self, context: AgentContext) -> str:
        research_context = context.gathered_info.get("research", "No prior research available.")

        prompt = f"""Based on the following research, propose a technical architecture:

Original Request: {context.original_query}

Research Context:
{research_context}

Provide:
1. Recommended Azure services/components
2. High-level architecture diagram (text-based)
3. Key design decisions and rationale
4. Scalability and security considerations
5. Estimated complexity (Low/Medium/High)

Focus on Microsoft/Azure technologies with Phi SLM integration where applicable."""

        result = self.think(prompt, temperature=0.4)
        context.gathered_info["architecture"] = result
        print(f"[{self.name}] Architecture design complete.")
        return result


class BusinessAnalystAgent(PhiAgent):
    """Analyzes business value, ROI, and commercial aspects."""

    def __init__(self):
        super().__init__(
            name="Business Analyst Agent",
            role="You analyze business value, ROI, risks, and commercial viability of solutions.",
            expertise="ROI analysis, risk assessment, business case development, stakeholder management"
        )

    def run(self, context: AgentContext) -> str:
        research = context.gathered_info.get("research", "")
        architecture = context.gathered_info.get("architecture", "")

        prompt = f"""Perform a business analysis for the following:

Request: {context.original_query}

Technical Context:
{architecture[:500] if architecture else "Not yet available"}

Provide:
1. Business value and benefits
2. Estimated ROI (qualitative if no numbers given)
3. Key risks and mitigations
4. Success metrics (KPIs)
5. Recommended next steps

Be practical and business-focused."""

        result = self.think(prompt, temperature=0.5)
        context.gathered_info["business_analysis"] = result
        print(f"[{self.name}] Business analysis complete.")
        return result


class SynthesizerAgent(PhiAgent):
    """Synthesizes all agent outputs into a final coherent response."""

    def __init__(self):
        super().__init__(
            name="Synthesizer Agent",
            role="You synthesize multiple expert inputs into a clear, actionable executive summary.",
            expertise="Executive communication, solution presentation, decision support"
        )

    def run(self, context: AgentContext) -> str:
        all_insights = json.dumps(context.gathered_info, indent=2)

        prompt = f"""Synthesize the following expert analysis into a cohesive response:

Original Query: {context.original_query}

Expert Inputs:
{all_insights}

Create a final response that:
1. Directly answers the original query
2. Integrates insights from all experts
3. Provides clear, actionable recommendations
4. Is suitable for a senior stakeholder audience
5. Highlights the Microsoft Phi SLM advantage where relevant

Format: Executive Summary (3-4 paragraphs) followed by "Key Recommendations" bullet list."""

        result = self.think(prompt, temperature=0.6)
        print(f"[{self.name}] Synthesis complete.")
        return result


# ──────────────────────────────────────────────
# ORCHESTRATOR
# ──────────────────────────────────────────────
class AgentOrchestrator:
    """
    Coordinates multiple specialized agents.
    Runs them in parallel conceptually, sequentially in practice.
    """

    def __init__(self):
        self.research_agent = ResearchAgent()
        self.tech_agent = TechArchitectAgent()
        self.business_agent = BusinessAnalystAgent()
        self.synthesizer = SynthesizerAgent()
        print("Multi-Agent Orchestrator ready with 4 Phi-powered agents.")

    def run(self, query: str) -> str:
        """Execute the full multi-agent pipeline."""
        print(f"\n{'='*60}")
        print(f"ORCHESTRATING: {query[:80]}...")
        print(f"{'='*60}\n")

        context = AgentContext(original_query=query)

        # Phase 1: Parallel specialist analysis
        print("Phase 1: Specialist Analysis")
        print("-" * 40)
        self.research_agent.run(context)
        self.tech_agent.run(context)
        self.business_agent.run(context)

        # Phase 2: Synthesis
        print("\nPhase 2: Synthesis")
        print("-" * 40)
        final_answer = self.synthesizer.run(context)

        return final_answer


# ──────────────────────────────────────────────
# DEMO
# ──────────────────────────────────────────────
if __name__ == "__main__":
    orchestrator = AgentOrchestrator()

    # Example: SME-level query for a Wipro FDE scenario
    query = """
    A large financial services client wants to build an intelligent document processing
    system using Microsoft Phi SLMs to automate loan document review,
    extract key data, and flag compliance issues.
    What should we recommend as Wipro's Microsoft FDE team?
    """

    result = orchestrator.run(query.strip())

    print("\n" + "="*60)
    print("FINAL MULTI-AGENT RESPONSE")
    print("="*60)
    print(result)
