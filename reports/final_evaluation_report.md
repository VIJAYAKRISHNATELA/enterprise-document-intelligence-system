

# Advanced RAG — Final Evaluation Report

## 1. Project Overview

This project implements an Advanced Retrieval-Augmented Generation (RAG) pipeline to improve the quality of information retrieval and answer generation.

The system combines sparse retrieval, dense retrieval, hybrid retrieval, reranking, and query expansion techniques. Its performance is evaluated using the RAGAS evaluation framework.

### Project Objectives

- Improve document retrieval using multiple retrieval techniques.
- Combine keyword-based and semantic search.
- Improve retrieved context quality through reranking.
- Generate answers using retrieved information.
- Evaluate RAG performance using standard evaluation metrics.

---

## 2. Advanced RAG Architecture

The project implements the following pipeline:

1. User submits a question.
2. Dense retrieval retrieves semantically relevant documents.
3. BM25 retrieval finds documents using keyword matching.
4. Reciprocal Rank Fusion (RRF) combines both retrieval result lists.
5. Cross-Encoder reranking reorders retrieved documents based on relevance.
6. The selected context is passed to the Gemini model.
7. Gemini generates an answer using the retrieved context.

### Techniques Implemented

| Technique | Purpose |
|---|---|
| BM25 | Keyword-based sparse retrieval |
| Dense Retrieval | Semantic similarity-based retrieval |
| Hybrid Retrieval | Combines sparse and dense retrieval |
| RRF | Combines rankings from multiple retrievers |
| Cross-Encoder | Reranks retrieved documents |
| HYDE | Generates a hypothetical document to improve retrieval |
| Multi-Query Retrieval | Generates multiple query variations to improve retrieval |

---

## 3. RAGAS Evaluation

RAGAS was used to evaluate the quality of the RAG pipeline.

Four evaluation metrics were implemented.

### 3.1 Faithfulness

Measures whether the generated answer is supported by the retrieved context.

A higher score indicates that the answer is more grounded in the provided context.

### 3.2 Answer Relevancy

Measures how relevant the generated answer is to the user's question.

A higher score indicates that the answer addresses the question more effectively.

### 3.3 Context Precision

Measures whether the retrieved relevant information is ranked appropriately among the retrieved contexts.

A higher score indicates better retrieval ranking quality.

### 3.4 Context Recall

Measures how much of the information needed to answer the question is present in the retrieved context.

A higher score indicates better coverage of the reference answer.

---

## 4. Evaluation Dataset

An evaluation dataset containing 20 questions was prepared.

The questions cover topics such as:

- Artificial Intelligence
- Machine Learning
- Supervised and Unsupervised Learning
- Deep Learning
- Computer Vision
- Artificial Neural Networks
- Natural Language Processing
- Transformers
- Large Language Models
- Generative AI
- Reinforcement Learning
- Support Vector Machines
- Decision Trees
- Random Forest
- K-Nearest Neighbors
- Principal Component Analysis
- Overfitting
- Information Retrieval

Each dataset record contains a question and its corresponding ground-truth answer.

Retrieved contexts and generated answers were also prepared for RAGAS evaluation.

---

## 5. Evaluation Coverage

| Evaluation Detail | Result |
|---|---:|
| Total dataset questions | 20 |
| Fully evaluated questions | 15 |
| Not evaluated questions | 5 |
| Metrics per question | 4 |
| Completed metric scores | 60 |
| Expected metric scores | 80 |

### Evaluation Limitation

The evaluation was divided into four batches of five questions each.

The first three batches were successfully evaluated.

During the fourth batch, the Gemini API repeatedly returned a `503 UNAVAILABLE` error, indicating temporary model/server unavailability.

The evaluation was stopped rather than making repeated API calls.

Therefore, the final metric averages are calculated using only the 15 successfully evaluated questions.

The remaining five questions were excluded from metric calculations and were not assigned zero scores.

---

## 6. Overall RAGAS Evaluation Results

The following results were obtained from the 15 successfully evaluated questions.

| Metric | Average Score |
|---|---:|
| Faithfulness | 0.9667 |
| Answer Relevancy | 0.7236 |
| Context Precision | 0.8556 |
| Context Recall | 0.8667 |

### Metric Interpretation

**Faithfulness — 0.9667**

This was the strongest metric. The generated answers were generally well-supported by the retrieved contexts.

**Answer Relevancy — 0.7236**

This was the weakest metric. Some generated answers did not address the user's questions effectively. Improving answer generation and retrieval quality is a key improvement area.

**Context Precision — 0.8556**

The retrieval pipeline generally ranked relevant information well, although there is room to improve ranking quality.

**Context Recall — 0.8667**

The retrieved contexts covered much of the information needed to answer the questions, but some relevant information was missed.

---

## 7. Question-Level Analysis

Question-level analysis was performed to identify strengths and weaknesses for individual questions.

### Strongest Results

| Question | Average Score |
|---|---:|
| Decision Tree | 1.0000 |
| Support Vector Machine | 0.9882 |
| Supervised Learning | 0.9871 |

### Weakest Results

| Question | Average Score |
|---|---:|
| Artificial Intelligence | 0.1875 |
| Deep Learning | 0.2500 |

### Additional Reported Result

| Question | Average Score |
|---|---:|
| Natural Language Processing | 0.9094 |

The Natural Language Processing score is included as an additional reported result. It is not among the weakest results because its score is higher than the Artificial Intelligence and Deep Learning scores.

The per-question average is a custom diagnostic average of the available four metric scores. It is not an official RAGAS aggregate score.

### Observations

- Decision Tree achieved the strongest result among the evaluated questions.
- Support Vector Machine and Supervised Learning also performed strongly.
- Artificial Intelligence and Deep Learning showed significant weaknesses.
- The Artificial Intelligence question did not retrieve sufficiently relevant information, resulting in weak evaluation scores.
- Answer Relevancy was the weakest metric for most evaluated questions.

---

## 8. Visualizations

Two visualizations were generated using Matplotlib.

### 8.1 Overall RAGAS Metric Comparison

File: `reports/ragas_metric_averages.png`

This chart compares the average scores of Faithfulness, Answer Relevancy, Context Precision, and Context Recall.

### 8.2 Question-Level Average Scores

File: `reports/question_average_scores.png`

This chart compares the custom average evaluation scores for the 15 successfully evaluated questions.

---

## 9. Limitations

The project has the following limitations:

1. Only 15 out of 20 questions were successfully evaluated.
2. The remaining five questions could not be evaluated because of temporary Gemini API 503 errors.
3. The evaluation results are preliminary and should not be treated as a complete 20-question evaluation.
4. Some questions, particularly Artificial Intelligence and Deep Learning, demonstrated retrieval and answer relevance weaknesses.
5. The evaluation dataset is relatively small and covers a limited range of topics.

---

## 10. Future Improvements

The following improvements can be considered:

1. Complete the evaluation of all 20 questions when the Gemini API is available.
2. Improve document chunking and metadata to improve retrieval quality.
3. Tune BM25 and dense retrieval parameters.
4. Experiment with different retrieval top-k values.
5. Improve Cross-Encoder reranking.
6. Improve answer-generation prompts to produce direct and relevant answers.
7. Expand the evaluation dataset with more diverse questions.
8. Compare the Advanced RAG pipeline against a basic RAG baseline.

---

## 11. Conclusion

This project successfully implemented an Advanced RAG pipeline combining BM25, dense retrieval, hybrid retrieval using Reciprocal Rank Fusion, Cross-Encoder reranking, HYDE, and Multi-Query Retrieval.

The system was evaluated using four RAGAS metrics: Faithfulness, Answer Relevancy, Context Precision, and Context Recall.

Out of 20 evaluation questions, 15 were successfully evaluated, producing 60 completed metric scores out of 80 expected scores.

The results show strong Faithfulness and promising Context Precision and Context Recall. Answer Relevancy remains the main area for improvement.

Although the evaluation was limited by temporary Gemini API availability issues, the project demonstrates the implementation and evaluation of several important Advanced RAG techniques.

**Project Status:** Advanced RAG implementation and preliminary evaluation completed.
