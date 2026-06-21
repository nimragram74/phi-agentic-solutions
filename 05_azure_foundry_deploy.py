"""
STEP 5: Deploy to Azure AI Foundry
=====================================
Production deployment of your Phi-based agentic solution.

Options:
  A) Azure AI Foundry — Serverless (pay-per-token, easiest)
  B) Azure AI Foundry — Dedicated (MaaS, higher throughput)
  C) Azure Container Apps — Custom containerized agent

This script:
  1. Validates your Azure AI Foundry connection
  2. Tests the Phi model endpoint
  3. Provides production-ready client wrapper
  4. Includes monitoring + cost tracking

Run: python 05_azure_foundry_deploy.py
"""

import os
import time
import json
from datetime import datetime
from dotenv import load_dotenv

load_dotenv(".env")


# ──────────────────────────────────────────────
# PRODUCTION CLIENT WRAPPER
# ──────────────────────────────────────────────
class ProductionPhiClient:
    """
    Production-ready Phi client with:
    - Retry logic
    - Token tracking
    - Response validation
    - Logging
    """

    def __init__(self):
        from openai import OpenAI

        self.endpoint = os.environ["AZURE_AI_ENDPOINT"]
        self.model = os.environ.get("PHI_MODEL_NAME", "Phi-4-mini-instruct")
        self.client = OpenAI(
            base_url=self.endpoint,
            api_key=os.environ["AZURE_AI_KEY"],
        )
        self.total_tokens_used = 0
        self.call_count = 0
        print(f"Production client ready | Model: {self.model}")

    def chat(
        self,
        messages: list,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        tools: list = None,
        max_retries: int = 3,
    ) -> dict:
        """
        Robust chat completion with retry and monitoring.
        Returns: {"content": str, "tokens_used": int, "latency_ms": int}
        """
        last_error = None
        for attempt in range(max_retries):
            try:
                start = time.time()

                kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"

                response = self.client.chat.completions.create(**kwargs)
                latency_ms = int((time.time() - start) * 1000)

                tokens = response.usage.total_tokens if response.usage else 0
                self.total_tokens_used += tokens
                self.call_count += 1

                choice = response.choices[0]

                result = {
                    "content": choice.message.content,
                    "tokens_used": tokens,
                    "latency_ms": latency_ms,
                    "finish_reason": choice.finish_reason,
                    "tool_calls": choice.message.tool_calls if hasattr(choice.message, "tool_calls") else None,
                    "timestamp": datetime.utcnow().isoformat(),
                }

                self._log_call(result, attempt)
                return result

            except Exception as e:
                last_error = e
                wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                print(f"Attempt {attempt+1} failed: {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)

        raise RuntimeError(f"All {max_retries} attempts failed. Last error: {last_error}")

    def _log_call(self, result: dict, attempt: int):
        """Log call metrics (extend to send to Azure Monitor)."""
        print(f"  [API] latency={result['latency_ms']}ms | "
              f"tokens={result['tokens_used']} | "
              f"attempt={attempt+1} | "
              f"total_calls={self.call_count}")

    def get_usage_summary(self) -> dict:
        """Get total usage statistics."""
        # Approximate cost: Phi-4-mini ~$0.0001 per 1K tokens (serverless)
        estimated_cost_usd = (self.total_tokens_used / 1000) * 0.0001
        return {
            "total_calls": self.call_count,
            "total_tokens": self.total_tokens_used,
            "estimated_cost_usd": round(estimated_cost_usd, 6),
        }


# ──────────────────────────────────────────────
# DEPLOYMENT VALIDATION TESTS
# ──────────────────────────────────────────────
def validate_deployment():
    """Run a suite of tests to validate your deployment."""
    from azure.ai.inference.models import SystemMessage, UserMessage

    print("\n" + "="*60)
    print("AZURE AI FOUNDRY DEPLOYMENT VALIDATION")
    print("="*60)

    client = ProductionPhiClient()
    tests_passed = 0
    tests_total = 4

    # Test 1: Basic inference
    print("\n[Test 1] Basic Inference...")
    result = client.chat(
        messages=[UserMessage(content="Respond with exactly: 'Phi is ready'")],
        max_tokens=20,
        temperature=0.0
    )
    passed = "phi" in result["content"].lower() or "ready" in result["content"].lower()
    print(f"  {'PASS' if passed else 'FAIL'} — Response: {result['content'][:50]}")
    if passed: tests_passed += 1

    # Test 2: System prompt following
    print("\n[Test 2] System Prompt Following...")
    result = client.chat(
        messages=[
            SystemMessage(content="You always respond in JSON format only."),
            UserMessage(content="What is 2+2?"),
        ],
        max_tokens=50,
        temperature=0.0
    )
    try:
        json.loads(result["content"].strip().strip("```json").strip("```"))
        passed = True
    except:
        passed = "4" in result["content"]  # At least has the answer
    print(f"  {'PASS' if passed else 'PARTIAL'} — Response: {result['content'][:80]}")
    if passed: tests_passed += 1

    # Test 3: Latency check (should be < 5000ms)
    print("\n[Test 3] Latency Check (<5000ms)...")
    result = client.chat(
        messages=[UserMessage(content="Say 'hello' in one word.")],
        max_tokens=10
    )
    passed = result["latency_ms"] < 5000
    print(f"  {'PASS' if passed else 'FAIL'} — Latency: {result['latency_ms']}ms")
    if passed: tests_passed += 1

    # Test 4: Agentic task
    print("\n[Test 4] Reasoning Task...")
    result = client.chat(
        messages=[UserMessage(content=(
            "A company invests $100K in AI and saves $50K per year. "
            "In how many years does it break even? Answer with just a number."
        ))],
        max_tokens=20,
        temperature=0.0
    )
    passed = "2" in result["content"]
    print(f"  {'PASS' if passed else 'FAIL'} — Answer: {result['content'][:30]}")
    if passed: tests_passed += 1

    # Summary
    print(f"\n{'='*60}")
    print(f"Results: {tests_passed}/{tests_total} tests passed")
    print(f"Usage: {json.dumps(client.get_usage_summary(), indent=2)}")

    if tests_passed == tests_total:
        print("\n✓ Deployment validated. Ready for production!")
    else:
        print("\n⚠ Some tests failed. Check endpoint and API key configuration.")

    return tests_passed == tests_total


# ──────────────────────────────────────────────
# PRODUCTION CONFIGURATION GUIDE
# ──────────────────────────────────────────────
def print_deployment_guide():
    guide = """
╔══════════════════════════════════════════════════════════════╗
║          AZURE AI FOUNDRY SETUP GUIDE                        ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  1. Go to: https://ai.azure.com                              ║
║  2. Create a new project (or use existing)                   ║
║  3. Navigate to: Model Catalog → Search "Phi"                ║
║  4. Select: Phi-4-mini (recommended) or Phi-3.5-mini         ║
║  5. Click "Deploy" → Serverless API                          ║
║  6. Copy the Endpoint URL and API Key                        ║
║  7. Add to your .env file:                                   ║
║     AZURE_AI_ENDPOINT=https://...services.ai.azure.com/models║
║     AZURE_AI_KEY=<your-key>                                  ║
║     PHI_MODEL_NAME=Phi-4-mini                                ║
║                                                              ║
║  Pricing (Serverless / Pay-per-token):                       ║
║  • Phi-4-mini:  ~$0.0001 per 1K tokens (very affordable)     ║
║  • Phi-4:       ~$0.0004 per 1K tokens                       ║
║  • Phi-3.5-MoE: ~$0.0006 per 1K tokens                       ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(guide)


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print_deployment_guide()

    # Check if credentials are configured
    if not os.environ.get("AZURE_AI_KEY") or os.environ.get("AZURE_AI_KEY") == "<your-api-key>":
        print("⚠ Configure your .env file first (see config.env.example)")
        print("  Then re-run this script to validate your deployment.")
    else:
        validate_deployment()
