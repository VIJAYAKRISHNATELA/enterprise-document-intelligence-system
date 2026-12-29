
from config import client

from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)


# =====================================
# 1. GEMINI EVALUATION MODEL
# =====================================

evaluator_llm = llm_factory(
    "gemini-3.5-flash-lite",
    provider="google",
    client=client
)


# =====================================
# 2. GEMINI EMBEDDING MODEL
# =====================================

evaluator_embeddings = GoogleEmbeddings(
    client=client,
    model="gemini-embedding-001"
)


# =====================================
# 3. FAITHFULNESS
# =====================================

faithfulness_metric = Faithfulness(
    llm=evaluator_llm
)


# =====================================
# 4. ANSWER RELEVANCY
# =====================================

answer_relevancy_metric = AnswerRelevancy(
    llm=evaluator_llm,
    embeddings=evaluator_embeddings
)


# =====================================
# 5. CONTEXT PRECISION
# =====================================

context_precision_metric = ContextPrecision(
    llm=evaluator_llm
)


# =====================================
# 6. CONTEXT RECALL
# =====================================

context_recall_metric = ContextRecall(
    llm=evaluator_llm
)


# =====================================
# 7. SUCCESS MESSAGE
# =====================================

print("Gemini evaluator initialized successfully!")
print("Gemini embeddings initialized successfully!")
print("All four RAGAS metrics initialized successfully!")
