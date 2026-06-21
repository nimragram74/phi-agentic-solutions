"""
STEP 1: Basic Phi Inference
===========================
Two modes:
  A) Azure AI Foundry (cloud) — recommended for production
  B) Local HuggingFace      — recommended for dev/offline

Run: python 01_basic_inference.py
"""

import os
from dotenv import load_dotenv

load_dotenv(".env")

# ─────────────────────────────────────────────
# MODE A: Azure AI Foundry (cloud inference)
# ─────────────────────────────────────────────
def run_phi_azure(prompt: str) -> str:
    """Call Phi via GitHub Models or Azure AI Foundry using openai-compatible SDK."""
    from openai import OpenAI

    client = OpenAI(
        base_url=os.environ["AZURE_AI_ENDPOINT"],
        api_key=os.environ["AZURE_AI_KEY"],
    )

    response = client.chat.completions.create(
        model=os.environ.get("PHI_MODEL_NAME", "Phi-4-mini"),
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant built on Microsoft Phi."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=512,
        temperature=0.7,
    )
    return response.choices[0].message.content


# ─────────────────────────────────────────────
# MODE B: Local HuggingFace inference
# ─────────────────────────────────────────────
def run_phi_local(prompt: str) -> str:
    """Load Phi model locally (requires GPU or CPU with patience)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    model_id = os.environ.get("LOCAL_MODEL_ID", "microsoft/Phi-3.5-mini-instruct")
    print(f"Loading model: {model_id} ...")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )

    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": prompt},
    ]

    # Phi chat template
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(inputs, max_new_tokens=512, temperature=0.7, do_sample=True)

    decoded = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
    return decoded


# ─────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────
if __name__ == "__main__":
    test_prompt = "Explain the difference between a SLM and LLM in 3 bullet points."

    # Toggle between cloud and local:
    USE_AZURE = os.environ.get("AZURE_AI_KEY", "").startswith("sk") or \
                len(os.environ.get("AZURE_AI_KEY", "")) > 10

    if USE_AZURE:
        print(">> Using Azure AI Foundry (cloud)")
        result = run_phi_azure(test_prompt)
    else:
        print(">> Using local HuggingFace model")
        result = run_phi_local(test_prompt)

    print("\n--- Phi Response ---")
    print(result)
