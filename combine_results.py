
import json
from pathlib import Path
from statistics import mean

# ==========================================
# CONFIGURATION
# ==========================================

REPORT_DIR = Path("reports")

BATCH_FILES = [
    REPORT_DIR / "batch_1_results.json",
    REPORT_DIR / "batch_2_results.json",
    REPORT_DIR / "batch_3_results.json"
]

OUTPUT_FILE = REPORT_DIR / "consolidated_results.json"

METRIC_NAMES = [
    "Faithfulness",
    "Answer Relevancy",
    "Context Precision",
    "Context Recall"
]

TOTAL_DATASET_QUESTIONS = 20


# ==========================================
# LOAD AND COMBINE RESULTS
# ==========================================

print("\n===================================")
print("ADVANCED RAG - RAGAS RESULT ANALYSIS")
print("===================================")

combined_results = []

for batch_file in BATCH_FILES:

    print(f"\nLoading: {batch_file}")

    if not batch_file.exists():
        raise FileNotFoundError(
            f"Result file not found: {batch_file}"
        )

    with open(batch_file, "r", encoding="utf-8") as file:
        batch_results = json.load(file)

    if not isinstance(batch_results, list):
        raise ValueError(
            f"Unexpected JSON structure in {batch_file}"
        )

    combined_results.extend(batch_results)

    print(
        f"Loaded {len(batch_results)} questions successfully!"
    )


# ==========================================
# CALCULATE METRIC SCORES
# ==========================================

metric_scores = {
    metric: [] for metric in METRIC_NAMES
}

question_summaries = []

for item in combined_results:

    question = item["question"]
    metrics = item.get("metrics", {})

    question_scores = {}

    for metric in METRIC_NAMES:

        metric_result = metrics.get(metric, {})
        score = metric_result.get("score")

        if isinstance(score, (int, float)):
            metric_scores[metric].append(float(score))
            question_scores[metric] = float(score)

        else:
            question_scores[metric] = None

    question_summaries.append({
        "question": question,
        "metrics": question_scores
    })


# ==========================================
# CALCULATE AVERAGES
# ==========================================

metric_summary = {}

print("\n===================================")
print("OVERALL RAGAS METRIC SCORES")
print("===================================")

for metric, scores in metric_scores.items():

    if scores:

        average_score = mean(scores)

        metric_summary[metric] = {
            "average_score": round(average_score, 4),
            "completed_scores": len(scores),
            "missing_scores": TOTAL_DATASET_QUESTIONS - len(scores)
        }

        print(f"\n{metric}")
        print(f"Average Score: {average_score:.4f}")
        print(f"Completed Scores: {len(scores)}")

    else:

        metric_summary[metric] = {
            "average_score": None,
            "completed_scores": 0,
            "missing_scores": TOTAL_DATASET_QUESTIONS
        }


# ==========================================
# EVALUATION COMPLETION
# ==========================================

total_completed_scores = sum(
    len(scores)
    for scores in metric_scores.values()
)

total_expected_scores = (
    TOTAL_DATASET_QUESTIONS * len(METRIC_NAMES)
)

evaluated_questions = sum(
    1
    for item in question_summaries
    if all(
        item["metrics"][metric] is not None
        for metric in METRIC_NAMES
    )
)

not_evaluated_questions = (
    TOTAL_DATASET_QUESTIONS - evaluated_questions
)

print("\n===================================")
print("EVALUATION COMPLETION")
print("===================================")

print(f"Dataset Questions: {TOTAL_DATASET_QUESTIONS}")
print(f"Fully Evaluated Questions: {evaluated_questions}")
print(f"Not Evaluated Questions: {not_evaluated_questions}")

print(
    f"Completed Metric Scores: "
    f"{total_completed_scores}/{total_expected_scores}"
)


# ==========================================
# SAVE CONSOLIDATED REPORT
# ==========================================

final_report = {
    "project": "Advanced RAG Evaluation",
    "evaluation_method": "RAGAS",
    "total_dataset_questions": TOTAL_DATASET_QUESTIONS,
    "fully_evaluated_questions": evaluated_questions,
    "not_evaluated_questions": not_evaluated_questions,
    "completed_metric_scores": total_completed_scores,
    "expected_metric_scores": total_expected_scores,
    "metric_summary": metric_summary,
    "question_results": question_summaries
}

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    json.dump(
        final_report,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n===================================")
print("CONSOLIDATION COMPLETED")
print("===================================")

print("Report saved successfully!")
print(f"Location: {OUTPUT_FILE.resolve()}")
