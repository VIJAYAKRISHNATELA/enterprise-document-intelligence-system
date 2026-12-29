
import json
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = Path("reports/consolidated_results.json")
OUTPUT_FILE = Path("reports/question_analysis.json")

METRICS = [
    "Faithfulness",
    "Answer Relevancy",
    "Context Precision",
    "Context Recall"
]


# ==========================================
# LOAD RESULTS
# ==========================================

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    report = json.load(file)

questions = report["question_results"]

print("\n========== QUESTION-LEVEL ANALYSIS ==========")


# ==========================================
# ANALYZE EACH QUESTION
# ==========================================

analysis_results = []

for item in questions:

    question = item["question"]
    scores = item["metrics"]

    available_scores = {
        metric: score
        for metric, score in scores.items()
        if score is not None
    }

    if not available_scores:
        continue

    average_score = sum(available_scores.values()) / len(available_scores)

    weakest_metric = min(
        available_scores,
        key=available_scores.get
    )

    strongest_metric = max(
        available_scores,
        key=available_scores.get
    )

    result = {
        "question": question,
        "average_score": round(average_score, 4),
        "weakest_metric": weakest_metric,
        "weakest_score": available_scores[weakest_metric],
        "strongest_metric": strongest_metric,
        "strongest_score": available_scores[strongest_metric],
        "metric_scores": available_scores
    }

    analysis_results.append(result)

    print(f"\nQuestion: {question}")
    print(f"Average Score: {average_score:.4f}")
    print(
        f"Weakest Metric: {weakest_metric} "
        f"({available_scores[weakest_metric]:.4f})"
    )


# ==========================================
# FIND BEST AND WORST QUESTIONS
# ==========================================

analysis_results.sort(
    key=lambda item: item["average_score"]
)

worst_questions = analysis_results[:3]
best_questions = analysis_results[-3:][::-1]

print("\n========== THREE WEAKEST QUESTIONS ==========")

for item in worst_questions:
    print(
        f"{item['question']} "
        f"-> {item['average_score']:.4f}"
    )

print("\n========== THREE BEST QUESTIONS ==========")

for item in best_questions:
    print(
        f"{item['question']} "
        f"-> {item['average_score']:.4f}"
    )


# ==========================================
# SAVE ANALYSIS
# ==========================================

final_analysis = {
    "total_questions_analyzed": len(analysis_results),
    "best_questions": best_questions,
    "weakest_questions": worst_questions,
    "all_question_results": analysis_results
}

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        final_analysis,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n===================================")
print("QUESTION ANALYSIS COMPLETED")
print("===================================")
print(f"Questions analyzed: {len(analysis_results)}")
print(f"Saved to: {OUTPUT_FILE.resolve()}")
