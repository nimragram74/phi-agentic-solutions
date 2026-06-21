"""
FINE-TUNING STEP 5: Deploy & Use Fine-Tuned Model
===================================================
Deploys the fine-tuned model to a production endpoint
and demonstrates using it in your agentic solution.

Run: python ft_05_deploy.py
"""

import os
import json
from dotenv import load_dotenv

load_dotenv(".env")

FOUNDRY_ENDPOINT = os.environ.get("FOUNDRY_ENDPOINT", "")
FOUNDRY_API_KEY  = os.environ.get("FOUNDRY_API_KEY", "")


def get_client():
    from openai import OpenAI
    return OpenAI(base_url=FOUNDRY_ENDPOINT, api_key=FOUNDRY_API_KEY)


def deploy_model(fine_tuned_model: str, deployment_name: str) -> bool:
    """Deploy fine-tuned model via Azure AI Foundry portal instructions."""
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║          DEPLOY VIA AZURE AI FOUNDRY PORTAL                  ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  1. Go to: https://ai.azure.com                              ║
║  2. Navigate to: Fine-tuning → Jobs                          ║
║  3. Find your completed job                                  ║
║  4. Click "Deploy" on your fine-tuned model:                 ║
║     {fine_tuned_model[:55]:<55} ║
║  5. Set Deployment name: {deployment_name:<35} ║
║  6. Choose capacity (50 TPM minimum)                         ║
║  7. Click Deploy — takes ~5 minutes                          ║
║                                                              ║
║  Then update your .env:                                      ║
║  FINETUNED_DEPLOYMENT={deployment_name:<36} ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)
    return True


def test_fine_tuned_model(client, deployment_name: str):
    """Test the deployed fine-tuned model with real queries."""
    test_queries = [
        "A hospital in Delhi asks if they can use Azure AI without data leaving India. What do you recommend?",
        "Compare Microsoft Phi-4-mini vs GPT-4o for a use case with no internet access.",
        "Our BFSI client needs an intelligent document processing system. What's the ROI?",
    ]

    print(f"\nTesting fine-tuned model: {deployment_name}")
    print("=" * 60)

    for query in test_queries:
        print(f"\nQ: {query}")
        print("-" * 40)
        response = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": "You are an expert Microsoft Azure AI Solutions Consultant at Wipro."},
                {"role": "user",   "content": query},
            ],
            max_tokens=400,
            temperature=0.3,
        )
        print(f"A: {response.choices[0].message.content}")


def integrate_with_agents(deployment_name: str):
    """Show how to use fine-tuned model in your agentic solution."""
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║     USE FINE-TUNED MODEL IN YOUR AGENTIC SOLUTION            ║
╚══════════════════════════════════════════════════════════════╝

Update your .env to point to the fine-tuned model:
  FOUNDRY_ENDPOINT={FOUNDRY_ENDPOINT}
  FOUNDRY_API_KEY=<your-key>
  PHI_MODEL_NAME={deployment_name}

Your existing scripts (02, 03, 04) will automatically use
the fine-tuned model — no code changes needed!

Fine-tuned model advantages in your pipeline:
  ✅ SME RAG Agent  — answers are Wipro/Azure-style by default
  ✅ Multi-Agent    — each specialist agent uses domain knowledge
  ✅ Tool-Use Agent — better understands your business context
    """)


if __name__ == "__main__":
    print("\n" + "="*60)
    print("DEPLOY FINE-TUNED MODEL")
    print("="*60)

    # Load fine-tuned model info
    if not os.path.exists("ft_job_info.json"):
        print("❌ ft_job_info.json not found. Run previous steps first.")
        exit(1)

    with open("ft_job_info.json") as f:
        info = json.load(f)

    fine_tuned_model = info.get("fine_tuned_model")
    if not fine_tuned_model:
        print("❌ No fine-tuned model found. Make sure training completed (Step 4).")
        exit(1)

    suffix = info.get("suffix", "wipro-consultant")
    deployment_name = f"ft-{suffix}"

    # Deploy
    deploy_model(fine_tuned_model, deployment_name)

    # Test (if deployment exists)
    deployment_name_env = os.environ.get("FINETUNED_DEPLOYMENT", "")
    if deployment_name_env:
        client = get_client()
        test_fine_tuned_model(client, deployment_name_env)
        integrate_with_agents(deployment_name_env)
    else:
        print("Once deployed, add FINETUNED_DEPLOYMENT=<name> to .env and re-run.")

    # Show evaluation summary
    if os.path.exists("ft_evaluation.json"):
        with open("ft_evaluation.json") as f:
            eval_data = json.load(f)
        print(f"""
📊 FINE-TUNING SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Base model:       {eval_data['base_model']['name']}
  Base score:       {eval_data['base_model']['avg_score']:.0%}
  Fine-tuned score: {eval_data['fine_tuned_model']['avg_score']:.0%}
  Improvement:      +{eval_data['improvement_pct']}%
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        """)
