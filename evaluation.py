
import json
import time
from pathlib import Path

from ragas_config import (
    faithfulness_metric,
    answer_relevancy_metric,
    context_precision_metric,
    context_recall_metric
)

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_FILE = Path("data/ragas_dataset.json")
REPORT_DIR = Path("reports")
OUTPUT_FILE = REPORT_DIR / "batch_4_results.json"

BATCH_SIZE = 5
BATCH_START = 15

DELAY_BETWEEN_METRICS = 20

REPORT_DIR.mkdir(exist_ok=True)

METRICS = {
    "faithfulness": faithfulness_metric,
    "answer_relevancy": answer_relevancy_metric,
    "context_precision": context_precision_metric,
    "context_recall": context_recall_metric
}


# ==========================================
# LOAD DATASET
# ==========================================

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("Dataset loaded successfully!")
print("Total questions:", len(dataset))


# ==========================================
# LOAD EXISTING RESULTS
# ==========================================

if OUTPUT_FILE.exists():
    with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
        results = json.load(file)

    print("Existing Batch 4 results loaded!")

else:
    results = {}


# ==========================================
# SELECT BATCH 4
# ==========================================

batch = dataset[BATCH_START:BATCH_START + BATCH_SIZE]

print("\n===================================")
print("STARTING / RESUMING BATCH 4")
print("Questions:", len(batch))
print("===================================")


# ==========================================
# EVALUATION LOOP
# ==========================================

for index, item in enumerate(batch):

    question_number = BATCH_START + index + 1

    question = item["question"]
    answer = item["answer"]
    contexts = item["contexts"]
    ground_truth = item["ground_truth"]

    print(f"\n========== QUESTION {question_number}/20 ==========")
    print(question)

    if question not in results:
        results[question] = {}

    for metric_name, metric in METRICS.items():

        existing_score = results[question].get(metric_name)

        # Skip successfully completed metrics
        if (
            isinstance(existing_score, dict)
            and existing_score.get("score") is not None
        ):
            print(f"{metric_name}: Already completed. Skipping.")
            continue

        print(f"\nRunning {metric_name.replace('_', ' ').title()}...")

        try:

            # Avoid sending requests too quickly
            print(f"Waiting {DELAY_BETWEEN_METRICS} seconds...")
            time.sleep(DELAY_BETWEEN_METRICS)

            if metric_name == "faithfulness":

                result = metric.score(
                    user_input=question,
                    response=answer,
                    retrieved_contexts=contexts
                )

            elif metric_name == "answer_relevancy":

                result = metric.score(
                    user_input=question,
                    response=answer
                )

            elif metric_name in [
                "context_precision",
                "context_recall"
            ]:

                result = metric.score(
                    user_input=question,
                    reference=ground_truth,
                    retrieved_contexts=contexts
                )

            results[question][metric_name] = {
                "score": result.value,
                "reason": getattr(result, "reason", None)
            }

            print(f"{metric_name.title()} Score: {result.value}")

            # Save after every successful metric
            with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
                json.dump(results, file, indent=4, ensure_ascii=False)

            print("Progress saved successfully!")

        except Exception as error:

            error_message = str(error)

            print(f"\nERROR in {metric_name}: {error_message}")

            results[question][metric_name] = {
                "score": None,
                "error": error_message
            }

            # Save the error so the script can resume
            with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
                json.dump(results, file, indent=4, ensure_ascii=False)

            # Stop on API/connection errors
            error_lower = error_message.lower()

            stop_keywords = [
                "429",
                "resource_exhausted",
                "503",
                "unavailable",
                "remoteprotocolerror",
                "server disconnected",
                "winerror 10054"
            ]

            if any(keyword in error_lower for keyword in stop_keywords):
                print("\nAPI or connection issue detected.")
                print("Stopping safely. You can resume later.")
                raise SystemExit(1)


# ==========================================
# FINAL BATCH SUMMARY
# ==========================================

print("\n===================================")
print("BATCH 4 EVALUATION FINISHED")
print("===================================")

for item in batch:

    question = item["question"]
    question_results = results.get(question, {})

    print(f"\nQuestion: {question}")

    for metric_name in METRICS:

        metric_result = question_results.get(metric_name, {})
        score = (
            metric_result.get("score")
            if isinstance(metric_result, dict)
            else None
        )

        print(f"{metric_name.title()}: {score}")


# ==========================================
# PROGRESS SUMMARY
# ==========================================

completed = 0
pending = 0

for item in batch:

    question_results = results.get(item["question"], {})

    for metric_name in METRICS:

        metric_result = question_results.get(metric_name, {})

        if (
            isinstance(metric_result, dict)
            and metric_result.get("score") is not None
        ):
            completed += 1
        else:
            pending += 1


print("\n===================================")
print("BATCH 4 PROGRESS")
print("===================================")

print(f"Completed metrics: {completed}/20")
print(f"Pending metrics: {pending}")

if pending == 0:
    print("Batch 4 is fully completed!")
else:
    print("Some metrics are pending. Run the script again to resume.")

print("\nResults saved to:")
print(OUTPUT_FILE.resolve())
