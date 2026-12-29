

# System Architecture

## 1. Overview

The Enterprise Document Intelligence System is designed to process documents, retrieve relevant information, and generate context-grounded answers using Large Language Models (LLMs).

The architecture combines multimodal document processing, Hybrid Retrieval-Augmented Generation (RAG), security mechanisms, function calling, and observability.

The system consists of two primary workflows:

1. **Document Ingestion:** Processes uploaded documents, extracts information, generates embeddings, and stores searchable content.
2. **Question Answering:** Retrieves relevant information from indexed documents, applies security checks, and generates answers using Google Gemini.

---

## 2. High-Level Architecture

The following diagram illustrates the major components and how they interact.

```mermaid
flowchart TD
    A["User"] --> B{"User Action"}

    B -->|Upload Document| C["Document Ingestion Pipeline"]
    B -->|Ask Question| D["Question Answering Pipeline"]

    C --> E["Gemini File API"]
    E --> F["Multimodal Document Analysis"]
    F --> G["Text Extraction and Chunking"]
    G --> H["Gemini Embeddings"]
    H --> I[("ChromaDB")]

    D --> J["Prompt Injection Detection"]
    J --> K["PII Detection and Redaction"]

    K --> L["Dense Retrieval"]
    K --> M["BM25 Retrieval"]

    I --> L
    I --> M

    L --> N["Reciprocal Rank Fusion"]
    M --> N

    N --> O["Cross-Encoder Reranking"]
    O --> P["Retrieved Context Security Inspection"]
    P --> Q["Gemini Answer Generation"]
    Q --> R["Output PII Protection"]
    R --> S["Final Answer"]

    D -.-> T["Langfuse Observability"]
    L -.-> T
    M -.-> T
    O -.-> T
    Q -.-> T
```

---

## 3. Document Ingestion Workflow

The document ingestion pipeline converts uploaded files into searchable information.

### Workflow

1. The user provides a PDF or image.
2. The file is uploaded using the Google Gemini File API.
3. Gemini analyzes the document and extracts meaningful information.
4. Extracted content is prepared for indexing.
5. The document content is divided into searchable chunks.
6. Gemini generates vector embeddings using `gemini-embedding-001`.
7. Document chunks, embeddings, and metadata are stored in ChromaDB.

### Architecture

```mermaid
flowchart TD
    A["PDF / Image Upload"] --> B["File Validation"]
    B --> C["Gemini File API"]
    C --> D["Multimodal Analyzer"]
    D --> E["Extracted Document Content"]
    E --> F["Document Chunking"]
    F --> G["Embedding Generation"]
    G --> H[("ChromaDB Collection")]
    H --> I["Indexed Documents"]
```

### Main Components

| Component | Responsibility |
|---|---|
| `file_api_service.py` | Handles document uploads through Gemini File API |
| `multimodal_analyzer.py` | Analyzes uploaded document content |
| `document_pipeline.py` | Coordinates document processing |
| `document_indexer.py` | Prepares and stores searchable document chunks |
| `embedder.py` | Generates vector embeddings |
| `chroma_retriever.py` | Connects to the persistent ChromaDB collection |

---

## 4. Hybrid Retrieval-Augmented Generation

The question-answering pipeline uses Hybrid RAG to improve document retrieval.

Instead of depending on a single retrieval technique, the system combines dense vector retrieval and sparse keyword retrieval.

### 4.1 Dense Retrieval

Dense retrieval converts the user's question into an embedding and searches ChromaDB for semantically similar document chunks.

**Purpose:**

- Finds conceptually related content.
- Retrieves information even when the query uses different wording from the document.
- Uses vector similarity for semantic matching.

### 4.2 Sparse Retrieval with BM25

BM25 retrieves documents using keyword-based relevance scoring.

**Purpose:**

- Matches important query terms.
- Helps retrieve documents containing specific keywords.
- Complements semantic retrieval.

### 4.3 Reciprocal Rank Fusion (RRF)

RRF combines the ranked results from dense retrieval and BM25.

It uses the following formula:

\[
RRF(d) = \sum_{r \in R} \frac{1}{k + rank_r(d)}
\]

Where:

- \(d\) represents a document.
- \(R\) represents the retrieval result lists.
- \(rank_r(d)\) represents the document's rank in a retrieval list.
- \(k\) is a ranking constant, configured as 60 in this project.

### 4.4 Cross-Encoder Reranking

After RRF combines the candidate results, a cross-encoder evaluates query-document relevance.

Unlike bi-encoder retrieval, a cross-encoder evaluates the query and document together to produce a relevance score.

The system then sorts the candidate documents using these scores.

### Hybrid Retrieval Workflow

```mermaid
flowchart TD
    A["User Question"] --> B["Query Embedding"]
    A --> C["BM25 Search"]

    B --> D["Dense Retrieval"]
    D --> E["Dense Results"]

    C --> F["BM25 Results"]

    E --> G["Reciprocal Rank Fusion"]
    F --> G

    G --> H["Combined Candidate Documents"]
    H --> I["Cross-Encoder Reranking"]
    I --> J["Final Ranked Contexts"]
```

### Main Components

| Component | Responsibility |
|---|---|
| `embedder.py` | Generates query and document embeddings |
| `bm25_index.py` | Builds the BM25 index |
| `bm25_retriever.py` | Performs sparse retrieval |
| `hybrid_retriever.py` | Coordinates dense retrieval, BM25, RRF, and reranking |
| `reranker.py` | Performs cross-encoder reranking |
| `answer_generator.py` | Generates answers using retrieved contexts |

---

## 5. Security Architecture

Security is integrated into the question-answering workflow to reduce risks associated with malicious inputs, sensitive information, and untrusted retrieved content.

### Security Workflow

```mermaid
flowchart TD
    A["User Question"] --> B["Prompt Injection Detection"]
    B --> C["PII Detection and Redaction"]
    C --> D["Hybrid Retrieval"]
    D --> E["Retrieved Context Inspection"]
    E --> F["Unsafe Context Filtering"]
    F --> G["Gemini Answer Generation"]
    G --> H["Output PII Detection"]
    H --> I["Protected Final Answer"]
```

### Security Mechanisms

| Mechanism | Purpose |
|---|---|
| Prompt Injection Detection | Identifies potentially malicious instructions in user input |
| PII Redaction | Detects and redacts supported sensitive information |
| Tool Authorization | Validates permitted function calls and arguments |
| Malicious Context Inspection | Identifies potentially malicious instructions in retrieved content |
| Gemini Safety Settings | Configures model safety categories |
| Output PII Protection | Checks generated answers for supported PII patterns |

### Security Considerations

- Retrieved documents are treated as untrusted reference data.
- Instructions embedded in retrieved content should not override system instructions.
- Tool arguments are validated before execution.
- PII detection is pattern-based and is not guaranteed to identify every sensitive value.
- Documents uploaded through Gemini File API are processed by Google's services.

---

## 6. Gemini Function Calling

The system uses Gemini function calling to support document search through predefined application tools.

### Workflow

1. The user submits a question.
2. Gemini determines whether a document-search function is required.
3. The application receives the function-call request.
4. Tool arguments are validated.
5. Authorization checks are performed.
6. The document-search function retrieves relevant information.
7. The function result is returned to Gemini.
8. Gemini generates the final response.

### Architecture

```mermaid
flowchart TD
    A["User Question"] --> B["Gemini Model"]
    B --> C{"Function Required?"}

    C -->|Yes| D["Function Call Request"]
    D --> E["Argument Validation"]
    E --> F["Authorization Check"]
    F --> G["Document Search Tool"]
    G --> H["Search Results"]
    H --> I["Gemini Model"]
    I --> J["Final Response"]

    C -->|No| J
```

---

## 7. Observability with Langfuse

Langfuse is integrated to provide observability into instrumented LLM and retrieval operations.

The project uses metadata-focused tracing to reduce exposure of sensitive information.

### Observed Operations

- Embedding generation.
- Dense retrieval.
- BM25 retrieval.
- Reciprocal Rank Fusion.
- Cross-encoder reranking.
- Answer generation.
- Overall RAG query execution.

### Privacy-Aware Tracing

The instrumented pipeline records operational metadata such as:

- Input lengths.
- Number of retrieved documents.
- Retrieval parameters.
- Execution status.
- Embedding dimensions.
- Reranking scores.

Raw user questions, retrieved document contents, and generated answers are not intentionally recorded in the inspected observations.

**Note:** This describes the instrumented pipeline observations that were tested. It does not imply that every operation or historical trace in the project is free of sensitive information.

---

## 8. RAGAS Evaluation

The system uses RAGAS to evaluate retrieval and answer-generation quality.

Four evaluation metrics are configured:

| Metric | What It Measures |
|---|---|
| Faithfulness | Whether generated answers are supported by retrieved contexts |
| Answer Relevancy | Whether answers address the user's question |
| Context Precision | Whether retrieved contexts are relevant |
| Context Recall | Whether relevant information is retrieved |

### Evaluation Results

The current evaluation covers 15 successfully evaluated questions from a 20-question dataset.

| Metric | Average Score |
|---|---:|
| Faithfulness | 0.9667 |
| Answer Relevancy | 0.7236 |
| Context Precision | 0.8556 |
| Context Recall | 0.8667 |

Five questions were not evaluated because of Gemini API availability issues.

The reported averages represent the completed evaluation subset.

Detailed evaluation outputs are stored in the `reports/` directory.

---

## 9. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Google Gemini | LLM and multimodal document understanding |
| Gemini Embeddings | Vector embedding generation |
| ChromaDB | Persistent vector storage |
| BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Retrieval result combination |
| Sentence Transformers | Cross-encoder reranking |
| Gemini Function Calling | Application tool integration |
| Langfuse | LLM observability |
| RAGAS | RAG evaluation |
| python-dotenv | Environment variable management |

---

## 10. Main Application Entry Points

The project provides two main execution paths.

### General RAG Application

```bash
python main.py
```

Runs the general question-answering pipeline against the indexed ChromaDB collection.

### Document-Specific Question Answering

```bash
python -m document_ingestion.run_document_qa
```

Processes a supplied document and supports questions scoped to that document.

A fresh installation requires document ingestion before general RAG question answering can return useful results.

---

## 11. Current Limitations

- RAGAS evaluation is currently complete for 15 out of 20 questions.
- PII detection uses pattern-based techniques and is not comprehensive.
- Answer quality depends on document quality and retrieval relevance.
- Gemini API availability and rate limits can affect execution.
- Multimodal extraction may not perfectly capture every table, chart, or visual detail.
- Function calling is a separate application workflow from the general `main.py` RAG pipeline.
- A fresh installation requires document ingestion to populate its local ChromaDB collection.

---

## 12. Future Improvements

- Expand the evaluation dataset and complete the remaining evaluations.
- Improve PII detection and security testing.
- Optimize retrieval and reranking performance.
- Add a web-based user interface.
- Improve document-level access control.
- Expand support for additional document formats.

---

## Author

**Vijaya Krishna**

B.Tech Computer Science and Engineering | 2026 Graduate

Interested in Artificial Intelligence, Machine Learning, NLP, LLMs, and Generative AI.

GitHub: https://github.com/VIJAYAKRISHNATELA

---

*This architecture document describes the implemented Enterprise Document Intelligence System and its major processing workflows.*
