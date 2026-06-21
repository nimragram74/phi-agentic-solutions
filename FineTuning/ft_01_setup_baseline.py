"""
FINE-TUNING STEP 1: Setup & Baseline
======================================
Before fine-tuning, ALWAYS measure how the base model performs.
This gives you a baseline to compare against after fine-tuning.

What this script does:
  1. Connects to Azure AI Foundry project endpoint
  2. Tests the BASE model on sample questions
  3. Records baseline scores to compare later

Prerequisites:
  - Azure AI Foundry project (ai.azure.com)
  - A deployed model (gpt-4.1-mini or gpt-4o-mini)
  - Project endpoint URL + API key

Run: python ft_01_setup_baseline.py
"""

import os
import json
from dotenv import load_dotenv

load_dotenv(".env")

# ── Azure AI Foundry Project credentials ──────────────────────
# These are DIFFERENT from GitHub Models credentials
# Get from: ai.azure.com → Your Project → Settings → Connection
FOUNDRY_ENDPOINT  = os.environ.get("FOUNDRY_ENDPOINT", "")
FOUNDRY_API_KEY   = os.environ.get("FOUNDRY_API_KEY", "")
BASE_MODEL        = os.environ.get("FINETUNE_BASE_MODEL", "gpt-4.1-mini")

# ── Sample test cases for YOUR domain ─────────────────────────
# Replace these with questions relevant to YOUR use case
TEST_CASES = [
    {
        "question": "What is the best approach for deploying Phi SLMs in a sovereign environment?",
        "expected_keywords": ["on-premise", "local", "data", "privacy", "edge"]
    },
    {
        "question": "How should we handle a client who has data residency requirements in India?",
        "expected_keywords": ["India", "residency", "azure", "region", "sovereign"]
    },
    {
        "question": "Explain the ROI of implementing AI document processing for a bank.",
        "expected_keywords": ["cost", "efficiency", "accuracy", "time", "savings"]
    },
    {
        "question": "What Azure services should I recommend for a RAG-based SME assistant?",
        "expected_keywords": ["AI Search", "Azure", "embedding", "vector", "storage"]
    },
    {
        "question": "How does Microsoft Phi compare to GPT-4o for edge deployments?",
        "expected_keywords": ["smaller", "efficient", "local", "parameters", "edge"]
    },
]


def get_client():
    from openai import OpenAI
    return OpenAI(base_url=FOUNDRY_ENDPOINT, api_key=FOUNDRY_API_KEY)


def score_response(response: str, keywords: list) -> float:
    """Simple keyword-based scoring (0.0 to 1.0)."""
    response_lower = response.lower()
    hits = sum(1 for kw in keywords if kw.lower() in response_lower)
    return round(hits / len(keywords), 2)


def run_baseline():
    """Test the base model and record scores."""
    client = get_client()
    results = []
    total_score = 0

    print(f"\nBaseline evaluation: {BASE_MODEL}")
    print("=" * 60)

    for i, test in enumerate(TEST_CASES, 1):
        print(f"\n[{i}/{len(TEST_CASES)}] Q: {test['question'][:60]}...")

        response = client.chat.completions.create(
            model=BASE_MODEL,
            messages=[
                {"role": "system", "content": "You are an expert Microsoft Azure and AI solutions consultant."},
                {"role": "user", "content": test["question"]},
            ],
            max_tokens=300,
            temperature=0.3,
        )
        answer = response.choices[0].message.content
        score = score_response(answer, test["expected_keywords"])
        total_score += score

        print(f"   Answer: {answer[:150]}...")
        print(f"   Score:  {score} ({int(score*100)}%)")

        results.append({
            "question": test["question"],
            "answer": answer,
            "score": score,
            "expected_keywords": test["expected_keywords"],
        })

    avg_score = round(total_score / len(TEST_CASES), 2)
    print(f"\n{'='*60}")
    print(f"BASELINE AVERAGE SCORE: {avg_score} ({int(avg_score*100)}%)")
    print(f"{'='*60}")
    print(f"\n→ After fine-tuning, re-run this script to compare improvement.")

    # Save baseline
    with open("baseline_results.json", "w") as f:
        json.dump({"model": BASE_MODEL, "avg_score": avg_score, "results": results}, f, indent=2)
    print(f"Saved to: baseline_results.json")

    return avg_score


if __name__ == "__main__":
    if not FOUNDRY_ENDPOINT or not FOUNDRY_API_KEY:
        print("""
⚠️  FOUNDRY_ENDPOINT and FOUNDRY_API_KEY not set.

Add to your .env file:
  FOUNDRY_ENDPOINT=https://<resource>.services.ai.azure.com/api/projects/<project>/openai/v1/
  FOUNDRY_API_KEY=<your-project-api-key>
  FINETUNE_BASE_MODEL=gpt-4.1-mini

Get these from: ai.azure.com → Your Project → Settings
        """)
    else:
        run_baseline()
