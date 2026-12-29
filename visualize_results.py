
import json
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================
# 1. LOAD CONSOLIDATED EVALUATION RESULTS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"

INPUT_FILE = REPORTS_DIR / "consolidated_results.json"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    results = json.load(file)

print("Evaluation results loaded successfully!")

metric_summary = results["metric_summary"]
question_results = results["question_results"]


# ==========================================
# 2. VISUALIZE AVERAGE RAGAS METRICS
# ==========================================

metric_names = list(metric_summary.keys())

metric_scores = [
    metric_summary[name]["average_score"]
    for name in metric_names
]

plt.figure(figsize=(10, 6))

bars = plt.bar(metric_names, metric_scores)

plt.title("Average RAGAS Evaluation Metrics")
plt.xlabel("RAGAS Metrics")
plt.ylabel("Average Score")
plt.ylim(0, 1.1)

plt.xticks(rotation=15)

# Display score above each bar
for bar, score in zip(bars, metric_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        f"{score:.4f}",
        ha="center"
    )

plt.tight_layout()

metric_chart_path = REPORTS_DIR / "ragas_metric_averages.png"

plt.savefig(metric_chart_path, dpi=300)
plt.show()
plt.close()

print(f"Metric chart saved: {metric_chart_path}")


# ==========================================
# 3. VISUALIZE QUESTION-LEVEL PERFORMANCE
# ==========================================

questions = [
    item["question"]
    for item in question_results
]

question_scores = []

for item in question_results:

    metrics = item["metrics"]

    valid_scores = [
        score
        for score in metrics.values()
        if score is not None
    ]

    average_score = (
        sum(valid_scores) / len(valid_scores)
        if valid_scores
        else 0
    )

    question_scores.append(average_score)


plt.figure(figsize=(12, 8))

plt.barh(questions, question_scores)

plt.title(
    "Question-Level Performance "
    "(Custom Average of Four RAGAS Metrics)"
)

plt.xlabel("Average Score")
plt.ylabel("Evaluation Questions")
plt.xlim(0, 1.1)

plt.gca().invert_yaxis()

plt.tight_layout()

question_chart_path = REPORTS_DIR / "question_average_scores.png"

plt.savefig(question_chart_path, dpi=300)
plt.show()
plt.close()

print(f"Question chart saved: {question_chart_path}")


# ==========================================
# 4. FINAL SUMMARY
# ==========================================

print("\n========== VISUALIZATION SUMMARY ==========")

print("Total dataset questions:",
      results["total_dataset_questions"])

print("Fully evaluated questions:",
      results["fully_evaluated_questions"])

print("Not evaluated questions:",
      results["not_evaluated_questions"])

print("\nGenerated charts:")
print("1. ragas_metric_averages.png")
print("2. question_average_scores.png")

print("\nVisualization completed successfully!")
