"""
FINE-TUNING STEP 4: Monitor Job & Evaluate Results
====================================================
Polls the fine-tuning job until completion, then runs
the SAME test cases from Step 1 to compare:
  Base model score  vs  Fine-tuned model score

Run: python ft_04_monitor_evaluate.py
"""

import os
import json
import time
from dotenv import load_dotenv

load_dotenv(".env")

FOUNDRY_ENDPOINT = os.environ.get("FOUNDRY_ENDPOINT", "")
FOUNDRY_API_KEY  = os.environ.get("FOUNDRY_API_KEY", "")


def get_client():
    from openai import OpenAI
    return OpenAI(base_url=FOUNDRY_ENDPOINT, api_key=FOUNDRY_API_KEY)


# ══════════════════════════════════════════════════════
# MONITOR JOB
# ══════════════════════════════════════════════════════
def monitor_job(client, job_id: str, poll_interval: int = 60):
    """Poll job until completion and show live status."""
    print(f"\nMonitoring job: {job_id}")
    print(f"Checking every {poll_interval}s... (Ctrl+C to stop polling)\n")

    # Status map with meaning
    STATUS_LABELS = {
        "validating_files": "📋 Validating training files...",
        "queued":           "⏳ Queued — waiting for GPU...",
        "running":          "🏃 Training in progress...",
        "succeeded":        "✅ Training complete!",
        "failed":           "❌ Training failed",
        "cancelled":        "🚫 Job cancelled",
    }

    start = time.time()

    while True:
        job = client.fine_tuning.jobs.retrieve(job_id)
        status = job.status
        elapsed = int((time.time() - start) / 60)
        label = STATUS_LABELS.get(status, f"📊 {status}")

        print(f"[{elapsed:3d} min] {label}")

        if status in ("succeeded", "failed", "cancelled"):
            if status == "succeeded":
                model_id = job.fine_tuned_model
                tokens   = getattr(job, "trained_tokens", "N/A")
                print(f"\n{'='*60}")
                print(f"✅ FINE-TUNING COMPLETE")
                print(f"   Fine-tuned model: {model_id}")
                print(f"   Trained tokens:   {tokens}")
                print(f"{'='*60}")
                return model_id
            else:
                error = getattr(job, "error", "Unknown error")
                print(f"\n❌ Job {status}: {error}")
                return None

        # Show recent events (training steps)
        try:
            events = client.fine_tuning.jobs.list_events(job_id, limit=3)
            for event in reversed(list(events)):
                if hasattr(event, "message"):
                    print(f"         └─ {event.message}")
        except Exception:
            pass

        time.sleep(poll_interval)


# ══════════════════════════════════════════════════════
# EVALUATE: Compare base vs fine-tuned
# ══════════════════════════════════════════════════════
def score_response(response: str, keywords: list) -> float:
    response_lower = response.lower()
    hits = sum(1 for kw in keywords if kw.lower() in response_lower)
    return round(hits / len(keywords), 2)


def evaluate_model(client, model_name: str, test_cases: list) -> dict:
    """Run test cases against a model and return scores."""
    results = []
    total = 0

    for test in test_cases:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are an expert Microsoft Azure AI Solutions Consultant at Wipro."},
                {"role": "user",   "content": test["question"]},
            ],
            max_tokens=300,
            temperature=0.2,
        )
        answer = resp.choices[0].message.content
        score  = score_response(answer, test["expected_keywords"])
        total += score
        results.append({"question": test["question"], "answer": answer, "score": score})

    avg = round(total / len(test_cases), 2) if test_cases else 0
    return {"model": model_name, "avg_score": avg, "results": results}


if __name__ == "__main__":
    print("\n" + "="*60)
    print("MONITOR & EVALUATE FINE-TUNING JOB")
    print("="*60)

    # Load job info
    if not os.path.exists("ft_job_info.json"):
        job_id = input("Enter your Job ID (ftjob-...): ").strip()
    else:
        with open("ft_job_info.json") as f:
            info = json.load(f)
        job_id = info["job_id"]
        print(f"Loaded job ID from ft_job_info.json: {job_id}")

    client = get_client()

    # Monitor
    fine_tuned_model = monitor_job(client, job_id)

    if not fine_tuned_model:
        print("Job did not complete successfully. Check portal for details.")
        exit(1)

    # Save fine-tuned model name
    with open("ft_job_info.json") as f:
        info = json.load(f)
    info["fine_tuned_model"] = fine_tuned_model
    with open("ft_job_info.json", "w") as f:
        json.dump(info, f, indent=2)

    # Evaluate
    print("\n" + "="*60)
    print("EVALUATION: Base vs Fine-Tuned")
    print("="*60)

    # Load test cases from baseline
    if os.path.exists("baseline_results.json"):
        with open("baseline_results.json") as f:
            baseline = json.load(f)
        test_cases = [
            {"question": r["question"], "expected_keywords": r["expected_keywords"]}
            for r in baseline["results"]
        ]
        base_model    = baseline["model"]
        base_avg      = baseline["avg_score"]
        print(f"\nBase model ({base_model}) baseline score: {base_avg} ({int(base_avg*100)}%)")
    else:
        print("No baseline_results.json found. Run ft_01_setup_baseline.py first.")
        exit(1)

    print(f"\nEvaluating fine-tuned model: {fine_tuned_model}")
    ft_results = evaluate_model(client, fine_tuned_model, test_cases)
    ft_avg = ft_results["avg_score"]

    # Compare
    improvement = round((ft_avg - base_avg) * 100, 1)
    print(f"\n{'='*60}")
    print(f"RESULTS COMPARISON")
    print(f"{'='*60}")
    print(f"  Base model score:       {base_avg:.2f} ({int(base_avg*100)}%)")
    print(f"  Fine-tuned model score: {ft_avg:.2f}  ({int(ft_avg*100)}%)")
    print(f"  Improvement:            +{improvement}%")
    print(f"{'='*60}")

    if improvement > 5:
        print("\n✅ Fine-tuned model is significantly better — ready to deploy!")
    elif improvement > 0:
        print("\n⚠️ Small improvement. Consider more data or more epochs.")
    else:
        print("\n❌ No improvement. Check data quality or try different hyperparameters.")

    # Save comparison
    with open("ft_evaluation.json", "w") as f:
        json.dump({
            "base_model":       {"name": base_model, "avg_score": base_avg},
            "fine_tuned_model": {"name": fine_tuned_model, "avg_score": ft_avg},
            "improvement_pct":  improvement,
            "results":          ft_results["results"],
        }, f, indent=2)
    print("\nSaved evaluation to: ft_evaluation.json")
    print("\nNext: Run ft_05_deploy.py to deploy the fine-tuned model")
