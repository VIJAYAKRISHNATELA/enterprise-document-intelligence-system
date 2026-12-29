# Enterprise Document Intelligence System

An AI-powered document question-answering system built using Google Gemini, Multimodal AI, and Hybrid Retrieval-Augmented Generation (RAG).

The system enables users to upload documents, extract meaningful information, retrieve relevant content, and generate context-grounded answers while incorporating security mechanisms to protect against prompt injection and sensitive information exposure.

## Project Overview

Traditional document processing systems often require users to manually search through lengthy documents to find relevant information.

This project addresses that problem by combining multimodal document understanding with Retrieval-Augmented Generation (RAG).

Users can process PDF documents and images, ask natural-language questions, and receive answers based on retrieved document content.

The system also integrates retrieval optimization, security controls, observability, and evaluation mechanisms.

## Key Features

### 1. Multimodal Document Processing

- Supports PDF and image ingestion (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`).
- Uses Google Gemini File API.
- Extracts meaningful information from documents.
- Supports document understanding involving text, tables, charts, and visual content.

### 2. Hybrid Retrieval-Augmented Generation

- Dense vector retrieval using ChromaDB.
- Sparse retrieval using BM25.
- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- Cross-encoder reranking for relevance improvement.
- Context-grounded answer generation using Gemini.

### 3. Gemini Function Calling

- Uses function calling to search indexed documents.
- Validates tool arguments.
- Restricts unauthorized tool execution.

### 4. Security and Privacy

- Prompt-injection detection.
- PII detection and redaction.
- Tool authorization and argument validation.
- Malicious-context inspection.
- Gemini safety settings.
- Output PII protection.

### 5. Observability with Langfuse

- Pipeline tracing and execution observations.
- Retrieval-stage monitoring.
- Metadata-focused observations for debugging and performance analysis.
- Privacy-conscious tracing designed to avoid logging raw questions, document contents, and generated answers in the instrumented pipeline.

### 6. RAG Evaluation

The project uses RAGAS to evaluate:

- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall

Evaluation results are available in the `reports/` directory.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM | Google Gemini |
| Embeddings | gemini-embedding-001 |
| Vector Database | ChromaDB |
| Sparse Retrieval | BM25 |
| Retrieval Fusion | Reciprocal Rank Fusion |
| Reranking | Sentence Transformers Cross-Encoder |
| Document Processing | Gemini File API |
| Function Calling | Gemini Function Calling |
| Security | Custom Python security modules |
| Observability | Langfuse |
| Evaluation | RAGAS |
| Environment Management | python-dotenv |

## System Architecture

The system follows a document ingestion and question-answering workflow.

### Document Ingestion

1. User provides a PDF or image.
2. The document is uploaded using Gemini File API.
3. Gemini analyzes the document.
4. Extracted information is prepared for indexing.
5. Document content is divided into searchable chunks.
6. Gemini embeddings are generated.
7. Chunks and embeddings are stored in ChromaDB.

### Question Answering

1. User submits a natural-language question.
2. Prompt-injection and PII checks are performed.
3. Dense retrieval searches the ChromaDB collection.
4. BM25 performs sparse retrieval.
5. RRF combines retrieval results.
6. A cross-encoder reranks candidate documents.
7. Retrieved contexts undergo security inspection.
8. Gemini generates an answer using the retrieved context.
9. Output PII protection is applied.
10. Langfuse records instrumented pipeline observations.

## Project Structure

```text
enterprise-document-intelligence-system/
│
├── data/
│   ├── evaluation_dataset.json
│   ├── ragas_dataset.json
│   └── machine_learning_notes.pdf
│
├── docs/
│   └── architecture.md
│
├── document_ingestion/
│   ├── document_indexer.py
│   ├── document_pipeline.py
│   ├── file_api_service.py
│   ├── multimodal_analyzer.py
│   ├── run_document_qa.py
│   └── test_*.py
│
├── function_calling/
│   ├── document_tools.py
│   ├── gemini_function_handler.py
│   └── test_document_tools.py
│
├── security/
│   ├── injection_detector.py
│   ├── pii_redactor.py
│   ├── safety_config.py
│   └── test_*.py
│
├── reports/
│   ├── batch_1_results.json
│   ├── batch_2_results.json
│   ├── batch_3_results.json
│   ├── batch_4_results.json
│   ├── consolidated_results.json
│   ├── final_evaluation_report.md
│   ├── question_analysis.json
│   └── evaluation charts
│
├── config.py
├── chroma_retriever.py
├── embedder.py
├── bm25_index.py
├── bm25_retriever.py
├── combine_results.py
├── hybrid_retriever.py
├── reranker.py
├── answer_generator.py
├── evaluation.py
├── evaluation_pipeline.py
├── ragas_config.py
├── langfuse_config.py
├── main.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

The structure above shows the main project components rather than every individual test and utility file. Local database files, virtual environments, cache folders, and generated Python bytecode are excluded from the repository.

## Installation and Setup

### Prerequisites

- Python 3.12
- Google Gemini API key
- Langfuse account (for observability)

### 1. Clone the Repository

```bash
git clone https://github.com/VIJAYAKRISHNATELA/enterprise-document-intelligence-system.git

cd enterprise-document-intelligence-system
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv tf_env

.\tf_env\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create your local `.env` file using the provided example.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Update `.env` with your actual credentials:

```env
GEMINI_API_KEY=your_gemini_api_key

LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Never commit your actual API keys or credentials.

Langfuse credentials are required for observability features. Gemini credentials are required for document processing and answer generation.

## Running the Application

### General RAG Question Answering

```bash
python main.py
```

Enter a question when prompted.

Example:

```text
What is machine learning?
```

The application retrieves relevant document contexts and generates an answer using Gemini.

### Document Ingestion and Question Answering

```bash
python -m document_ingestion.run_document_qa
```

Follow the prompts to provide a supported PDF or image and ask questions about the document.

**Important:** A fresh clone does not include the local ChromaDB database because database files are excluded from Git. Ingest documents before running general RAG question answering.

## RAGAS Evaluation Results

The project uses four RAGAS metrics to evaluate retrieval and answer quality.

The current consolidated evaluation covers 15 successfully evaluated questions from a 20-question dataset.

| Metric | Average Score |
|---|---:|
| Faithfulness | 0.9667 |
| Answer Relevancy | 0.7236 |
| Context Precision | 0.8556 |
| Context Recall | 0.8667 |

**Evaluation coverage:** 15 out of 20 questions.

Five questions were not evaluated because of API service availability issues during evaluation.

These scores represent the completed evaluation subset, not the entire 20-question dataset.

Detailed results are available in:

- `reports/consolidated_results.json`
- `reports/final_evaluation_report.md`
- `reports/question_analysis.json`

## Security Considerations

The project incorporates multiple security mechanisms:

- Input prompt-injection detection.
- PII redaction before downstream processing.
- Tool authorization and argument validation.
- Malicious retrieved-context inspection.
- Output PII protection.
- Configurable Gemini safety settings.
- Metadata-focused Langfuse tracing.

**Privacy limitations:**

- PII detection uses pattern-based techniques and is not guaranteed to identify every sensitive value.
- Names and other unrecognized personal information may remain.
- Documents uploaded through Gemini File API are sent to Google's services for processing.
- The privacy-conscious tracing description applies to the instrumented pipeline and does not imply that historical traces or every operation are free of sensitive information.

## Current Limitations

- RAGAS evaluation is currently complete for 15 of 20 questions.
- Answer quality depends on document quality and retrieval relevance.
- Pattern-based PII detection is not comprehensive.
- Gemini API availability and rate limits can affect execution.
- Multimodal extraction may not perfectly capture every table, chart, or visual detail.
- A fresh installation requires document ingestion before general RAG queries can return useful results.

## Future Improvements

- Expand the evaluation dataset and complete the remaining evaluations.
- Improve PII detection and security testing.
- Optimize retrieval and reranking performance.
- Add a web-based user interface.
- Improve document-level access control.
- Expand support for additional document formats.

## Author

**Vijaya Krishna**

B.Tech Computer Science and Engineering | 2026 Graduate

Interested in Artificial Intelligence, Machine Learning, NLP, LLMs, and Generative AI.

GitHub: https://github.com/VIJAYAKRISHNATELA

---

*This project was developed as an AI/ML portfolio capstone focused on enterprise document intelligence, retrieval-augmented generation, security, and evaluation.*