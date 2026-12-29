import json

from pathlib import Path

from evaluation_pipeline import run_rag_pipeline


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "data" / "evaluation_dataset.json"
OUTPUT_FILE = BASE_DIR / "data" / "ragas_dataset.json"


with open(INPUT_FILE, "r", encoding="utf-8") as file:
    dataset = json.load(file)


for index, sample in enumerate(dataset, start=1):

    question = sample["question"]

    print(f"\nProcessing question {index}/20:")
    print(question)

    contexts, answer = run_rag_pipeline(question)

    sample["contexts"] = contexts
    sample["answer"] = answer

    # Save progress after each question
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(dataset[:index], file, indent=4, ensure_ascii=False)

    print("Question processed successfully!")


print("\n========== DATASET GENERATION COMPLETED ==========")
print("Total processed:", len(dataset))
print("Saved to:", OUTPUT_FILE)