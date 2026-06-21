"""
FINE-TUNING STEP 2: Prepare Training Data
==========================================
Fine-tuning needs examples in this format:
  {"messages": [
      {"role": "system",    "content": "..."},
      {"role": "user",      "content": "question"},
      {"role": "assistant", "content": "ideal answer"}
  ]}

This script:
  A) Generates synthetic training data using the base model (distillation)
  B) Validates the data format
  C) Splits into train (80%) / validation (20%)

RULE: 50-500 HIGH QUALITY examples beats 1000+ low quality ones.

Run: python ft_02_prepare_data.py
"""

import os
import json
import re
import random
from dotenv import load_dotenv

load_dotenv(".env")

FOUNDRY_ENDPOINT = os.environ.get("FOUNDRY_ENDPOINT", "")
FOUNDRY_API_KEY  = os.environ.get("FOUNDRY_API_KEY", "")
BASE_MODEL       = os.environ.get("FINETUNE_BASE_MODEL", "gpt-4.1-mini")

# ── SYSTEM PROMPT for your fine-tuned model ───────────────────
# This is the persona/behavior you want to teach the model
SYSTEM_PROMPT = """You are an expert Microsoft Azure AI Solutions Consultant at Wipro.
You specialize in:
- Microsoft Phi SLMs (Small Language Models) for edge and sovereign deployments
- Azure AI Foundry for enterprise AI solutions
- Agentic AI architectures using Microsoft technologies
- Helping financial services, healthcare, and government clients adopt AI safely

Always give concise, practical, business-focused answers.
Reference specific Azure services and Microsoft products where relevant.
Speak from the perspective of a Wipro Field Delivery Executive (FDE)."""

# ── TOPIC AREAS to generate training data for ─────────────────
TRAINING_TOPICS = [
    "Microsoft Phi SLM edge deployments for financial services clients",
    "Azure AI Foundry vs competitor platforms (AWS Bedrock, Google Vertex)",
    "Sovereign AI and data residency for government clients in India",
    "ROI calculation for AI document processing automation",
    "Agentic AI architecture design using Azure AI Services",
    "Microsoft Copilot integration in enterprise workflows",
    "Azure AI Search + RAG architecture for knowledge management",
    "Fine-tuning vs prompt engineering vs RAG — when to use which",
    "AI compliance and responsible AI for BFSI sector",
    "Cost optimization for Azure AI deployments",
    "Phi-4-mini vs GPT-4o for on-premise deployments",
    "Multi-agent systems for business process automation",
]


def get_client():
    from openai import OpenAI
    return OpenAI(base_url=FOUNDRY_ENDPOINT, api_key=FOUNDRY_API_KEY)


# ══════════════════════════════════════════════════════
# OPTION A: GENERATE SYNTHETIC DATA (distillation)
# Use a powerful model to generate training examples
# ══════════════════════════════════════════════════════
def generate_training_data(num_examples: int = 60) -> list:
    """Generate training examples using the base model (distillation)."""
    client = get_client()
    all_examples = []

    per_topic = max(1, num_examples // len(TRAINING_TOPICS))

    for topic in TRAINING_TOPICS:
        print(f"\nGenerating {per_topic} examples for: {topic[:60]}...")

        prompt = f"""Generate {per_topic} diverse Q&A pairs about: {topic}

Context: You are creating training data for a Microsoft Azure AI consultant at Wipro
who helps enterprise clients in India adopt Microsoft AI solutions.

Return ONLY a JSON array like this:
[
  {{"question": "...", "answer": "..."}},
  ...
]

Requirements:
- Questions should be realistic client questions or internal team questions
- Answers should be expert-level, practical, and reference specific Microsoft products
- Answers should be 3-6 sentences (not too short, not too long)
- Vary the question style (how, what, why, compare, explain, recommend)"""

        try:
            response = client.chat.completions.create(
                model=BASE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=3000,
                temperature=0.9,
            )
            content = response.choices[0].message.content

            # Extract JSON
            match = re.search(r'\[.*\]', content, re.DOTALL)
            if match:
                examples = json.loads(match.group())
                all_examples.extend(examples)
                print(f"  ✅ Generated {len(examples)} examples")
            else:
                print(f"  ⚠️ Could not parse JSON response")
        except Exception as e:
            print(f"  ❌ Error: {e}")

    return all_examples


# ══════════════════════════════════════════════════════
# OPTION B: LOAD YOUR OWN MANUAL DATA
# Add your own curated examples here
# ══════════════════════════════════════════════════════
MANUAL_EXAMPLES = [
    {
        "question": "A client in Mumbai asks: our RBI regulations say customer data cannot leave India. Can we still use ChatGPT or Azure OpenAI?",
        "answer": "For RBI data residency compliance, Azure OpenAI deployed in the Central India region keeps all data within India's borders. Alternatively, Microsoft Phi SLMs can be deployed entirely on-premise on the client's own servers in India, ensuring zero data egress. We recommend Phi-4-mini on Azure India region or on-premise for maximum compliance. This satisfies RBI data localization requirements while still leveraging enterprise-grade AI capabilities."
    },
    {
        "question": "How does Microsoft Phi-4-mini compare to GPT-4o for a factory floor use case with no internet connectivity?",
        "answer": "Phi-4-mini is the clear choice for factory floor deployments without internet. At 3.8B parameters, it runs locally on a standard industrial PC with 8GB RAM, requiring no network connectivity. GPT-4o requires cloud access and cannot function offline. Phi-4-mini delivers approximately 8-12 tokens per second on CPU, suitable for real-time quality inspection, equipment diagnostics, and operator assistance. Microsoft has specifically optimized Phi for edge inference, making it ideal for sovereign and air-gapped environments."
    },
    {
        "question": "A client wants to build a document processing system for loan applications. What's the recommended architecture?",
        "answer": "I recommend an Azure AI Foundry-based architecture with three layers: First, Azure Document Intelligence for OCR and structured data extraction from loan documents. Second, Phi-4-mini or GPT-4.1-mini via Azure AI Foundry for intelligent field extraction, compliance flag detection, and narrative summarization. Third, Azure AI Search as a vector store for similarity matching against regulatory requirements. Azure Logic Apps automates the workflow orchestration. This architecture processes documents in under 30 seconds versus 2 days manually, with 95%+ accuracy, typically delivering ROI within 12-18 months for mid-size banks."
    },
    {
        "question": "What's the difference between fine-tuning and RAG? When should I recommend each to a client?",
        "answer": "RAG (Retrieval Augmented Generation) connects the model to your documents at inference time — the model retrieves relevant chunks and generates answers grounded in them. Fine-tuning adjusts the model's weights using your training examples, teaching it new behaviors or domain knowledge permanently. Use RAG when the knowledge changes frequently (policies, product catalogs, regulations) or when you need source citations. Use fine-tuning when you need consistent tone, format, or specialized reasoning that doesn't change often. For most Wipro enterprise clients, start with RAG — it's faster to implement and easier to update. Fine-tune only when RAG alone doesn't achieve the required quality."
    },
]


# ══════════════════════════════════════════════════════
# FORMAT + VALIDATE + SPLIT
# ══════════════════════════════════════════════════════
def format_as_jsonl(examples: list, system_prompt: str) -> list:
    """Convert Q&A pairs to fine-tuning JSONL format."""
    formatted = []
    for ex in examples:
        if "question" in ex and "answer" in ex:
            formatted.append({
                "messages": [
                    {"role": "system",    "content": system_prompt},
                    {"role": "user",      "content": ex["question"]},
                    {"role": "assistant", "content": ex["answer"]},
                ]
            })
    return formatted


def validate_jsonl(data: list) -> bool:
    """Validate fine-tuning data format."""
    errors = 0
    for i, item in enumerate(data):
        msgs = item.get("messages", [])
        if len(msgs) < 2:
            print(f"  ❌ Item {i}: needs at least 2 messages")
            errors += 1
        roles = [m["role"] for m in msgs]
        if "user" not in roles or "assistant" not in roles:
            print(f"  ❌ Item {i}: missing user or assistant message")
            errors += 1
        for msg in msgs:
            if not msg.get("content", "").strip():
                print(f"  ❌ Item {i}: empty content in {msg['role']} message")
                errors += 1

    if errors == 0:
        print(f"  ✅ All {len(data)} examples valid")
        return True
    else:
        print(f"  ⚠️ {errors} validation errors found")
        return False


def save_jsonl(data: list, filepath: str):
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    print(f"  Saved: {filepath} ({len(data)} examples)")


# ══════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "="*60)
    print("FINE-TUNING DATA PREPARATION")
    print("="*60)

    all_raw = list(MANUAL_EXAMPLES)  # Start with manual examples

    # Generate synthetic data if Foundry credentials available
    if FOUNDRY_ENDPOINT and FOUNDRY_API_KEY:
        print("\n[1] Generating synthetic training data via base model...")
        synthetic = generate_training_data(num_examples=60)
        all_raw.extend(synthetic)
        print(f"\n  Total raw examples: {len(all_raw)}")
    else:
        print("\n[1] Using manual examples only (no Foundry credentials)")
        print("    Add FOUNDRY_ENDPOINT + FOUNDRY_API_KEY to .env for auto-generation")

    # Format
    print("\n[2] Formatting as fine-tuning JSONL...")
    formatted = format_as_jsonl(all_raw, SYSTEM_PROMPT)
    print(f"  Formatted: {len(formatted)} examples")

    # Validate
    print("\n[3] Validating data format...")
    is_valid = validate_jsonl(formatted)
    if not is_valid:
        print("Fix errors before proceeding.")
        exit(1)

    # Shuffle + Split 80/20
    random.shuffle(formatted)
    split_idx = int(len(formatted) * 0.8)
    train_data = formatted[:split_idx]
    val_data   = formatted[split_idx:]

    print(f"\n[4] Splitting data: {len(train_data)} train / {len(val_data)} validation")

    # Save
    print("\n[5] Saving files...")
    save_jsonl(train_data, "ft_train.jsonl")
    save_jsonl(val_data,   "ft_val.jsonl")

    # Preview
    print("\n[6] Sample training example:")
    sample = train_data[0]["messages"]
    for msg in sample:
        print(f"  [{msg['role']}]: {msg['content'][:100]}...")

    print(f"""
✅ Training data ready!
   ft_train.jsonl — {len(train_data)} examples (for training)
   ft_val.jsonl   — {len(val_data)} examples  (for validation)

Next: Run ft_03_submit_job.py to start fine-tuning
""")
