"""
FINE-TUNING STEP 3: Submit Fine-Tuning Job
===========================================
Uploads training data to Azure AI Foundry and kicks off the training job.

Training types:
  SFT (Supervised Fine-Tuning) — teach new skills from examples   ← WE USE THIS
  DPO (Direct Preference)      — adjust tone/style
  RFT (Reinforcement)          — improve reasoning (o4-mini only)

Supported models for SFT:
  gpt-4.1-mini ✅  gpt-4.1 ✅  gpt-4o-mini ✅  gpt-4o ✅
  Llama-3.3-70B ✅  Phi-3 ✅ (via OSS path)

Run: python ft_03_submit_job.py
"""

import os
import time
import json
from dotenv import load_dotenv

load_dotenv(".env")

FOUNDRY_ENDPOINT = os.environ.get("FOUNDRY_ENDPOINT", "")
FOUNDRY_API_KEY  = os.environ.get("FOUNDRY_API_KEY", "")
BASE_MODEL       = os.environ.get("FINETUNE_BASE_MODEL", "gpt-4.1-mini")
JOB_SUFFIX       = os.environ.get("FINETUNE_SUFFIX", "wipro-azure-ai-consultant")


def get_client():
    from openai import OpenAI
    return OpenAI(base_url=FOUNDRY_ENDPOINT, api_key=FOUNDRY_API_KEY)


def upload_file(client, filepath: str, purpose: str = "fine-tune") -> str:
    """Upload a file and wait for processing."""
    print(f"  Uploading {filepath}...")
    with open(filepath, "rb") as f:
        file_obj = client.files.create(file=f, purpose=purpose)

    print(f"  File ID: {file_obj.id} | Waiting for processing...")

    # Wait until processed
    for attempt in range(30):
        status = client.files.retrieve(file_obj.id).status
        if status == "processed":
            print(f"  ✅ File ready: {file_obj.id}")
            return file_obj.id
        elif status == "error":
            raise RuntimeError(f"File processing failed: {file_obj.id}")
        time.sleep(10)

    raise TimeoutError(f"File {file_obj.id} not processed after 5 minutes")


def submit_sft_job(
    client,
    train_file_id: str,
    val_file_id: str,
    n_epochs: int = 3,
    learning_rate: float = 1.0,
) -> str:
    """Submit a Supervised Fine-Tuning job."""
    print(f"\n  Submitting SFT job...")
    print(f"  Model:    {BASE_MODEL}")
    print(f"  Suffix:   {JOB_SUFFIX}")
    print(f"  Epochs:   {n_epochs}")
    print(f"  LR mult:  {learning_rate}")

    job = client.fine_tuning.jobs.create(
        model=BASE_MODEL,
        training_file=train_file_id,
        validation_file=val_file_id,
        suffix=JOB_SUFFIX,
        method={"type": "supervised"},
        hyperparameters={
            "n_epochs": n_epochs,
            "learning_rate_multiplier": learning_rate,
        },
    )

    print(f"\n  ✅ Job submitted!")
    print(f"  Job ID:   {job.id}")
    print(f"  Status:   {job.status}")

    return job.id


def check_job_status(client, job_id: str) -> dict:
    """Get current job status and details."""
    job = client.fine_tuning.jobs.retrieve(job_id)
    return {
        "id": job.id,
        "status": job.status,
        "model": getattr(job, "fine_tuned_model", None),
        "created_at": job.created_at,
        "finished_at": getattr(job, "finished_at", None),
        "trained_tokens": getattr(job, "trained_tokens", None),
        "error": getattr(job, "error", None),
    }


if __name__ == "__main__":
    print("\n" + "="*60)
    print("FINE-TUNING JOB SUBMISSION")
    print("="*60)

    if not FOUNDRY_ENDPOINT or not FOUNDRY_API_KEY:
        print("""
⚠️  Missing credentials. Add to .env:
  FOUNDRY_ENDPOINT=https://<resource>.services.ai.azure.com/api/projects/<project>/openai/v1/
  FOUNDRY_API_KEY=<your-key>
  FINETUNE_BASE_MODEL=gpt-4.1-mini
  FINETUNE_SUFFIX=wipro-azure-ai-consultant
        """)
        exit(1)

    client = get_client()

    # Step 1: Upload files
    print("\n[1] Uploading training files...")
    train_file_id = upload_file(client, "ft_train.jsonl")
    val_file_id   = upload_file(client, "ft_val.jsonl")

    # Step 2: Submit job
    print("\n[2] Submitting fine-tuning job...")
    job_id = submit_sft_job(
        client,
        train_file_id,
        val_file_id,
        n_epochs=3,         # 2-5 for SFT (more = better fit, risk of overfitting)
        learning_rate=1.0,  # default; try 0.5-2.0
    )

    # Step 3: Save job ID for next steps
    with open("ft_job_info.json", "w") as f:
        json.dump({
            "job_id": job_id,
            "base_model": BASE_MODEL,
            "suffix": JOB_SUFFIX,
            "train_file": train_file_id,
            "val_file": val_file_id,
        }, f, indent=2)

    print(f"""
Saved job info to: ft_job_info.json

Training takes: 30 min – 2 hours depending on data size.

Next steps:
  1. Monitor progress: python ft_04_monitor_evaluate.py
  2. Or check in portal: ai.azure.com → Fine-tuning → Jobs → {job_id}
""")
