# 🚀 MultiPDF Research Agent: Structure-Aware Decoupled RAG Engine

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![Groq](https://img.shields.io/badge/Groq_LPU-F50537?style=for-the-badge)](https://groq.com/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

A production-grade, microservice-based Retrieval-Augmented Generation (RAG) system built to analyze complex academic PDFs (IEEE multi-column layouts, embedded Markdown tables, and structured figures).

---

## 🏗️ System Architecture Flowchart

```mermaid
flowchart TB
    subgraph Client ["Frontend Layer (Streamlit UI)"]
        A[User Uploads PDFs & Queries] --> B[Streamlit App]
        B --> C[API Client / HTTP Requests]
    end

    subgraph API ["API Gateway Layer (FastAPI Engine)"]
        C -->|POST /api/v1/ingest| D[Ingest Controller]
        C -->|POST /api/v1/chat| E[Chat Controller]
        D --> F[Lifespan Startup & Pre-warmer]
    end

    subgraph Parsing ["Ingestion & Document Intelligence"]
        D --> G[PDF Processing Pipeline]
        G --> H[Docling Layout Engine<br/>PyMuPDF fallback]
        H -->|Paragraphs, headings, tables<br/>+ page & bounding box| J[Layout Blocks]
    end

    subgraph Processing ["Chunking & Embedding Engine"]
        J --> L[Section-Aware Block Grouping]
        L --> M[Tables split by rows<br/>with repeated header]
        M --> N[Chunks + page/bbox spans]
        N --> O[Embedding Service]
        O -->|BAAI/bge-large-en-v1.5| P[1024-dim Vectors]
    end

    subgraph VectorDB ["Persistence & Storage Layer"]
        P --> Q[(Session FAISS Vector Store)]
        R[(Session Memory Buffer)] <--> E
    end

    subgraph RAG ["RAG Query & Evaluation Engine"]
        E --> X[Follow-up Query Rewriter<br/>gpt-oss-20b]
        X -->|Retrieve Top-K Chunks| Q
        Q -->|Retrieved Context| S[RAG Context Builder]
        R -->|Last-N Turns History| S
        S --> T[Prompt Template]
        T --> U[Groq Cloud LLM]
        U --> V[Answer Generation]
        V --> W[Grounding Heuristic]
        W & V -->|Response + Citations + Score| C
    end

```

---

## 🧭 RAG Approach

This is a **deterministic "advanced RAG" pipeline**, not an agentic one: every question goes through the same fixed steps (rewrite → retrieve → generate → cite), which keeps it cheap, fast, and measurable. On top of basic retrieve-then-generate it adds:

* **Layout-aware chunking**: chunks follow the paper's own sections and keep the page + bounding box of every paragraph they contain.
* **Query-intent routing**: summary/contribution questions retrieve more chunks (`SEARCH_TOP_K`) with section boosting; specific questions use `RETRIEVAL_K`.
* **Metadata reranking**: Abstract / Introduction / Methodology / Conclusion chunks are boosted for broad questions.
* **Hybrid retrieval**: BM25 keyword search and dense embeddings merged with Reciprocal Rank Fusion (evidence hit rate +2.8 points on QASPER test papers and +5.7 on unseen validation papers, see below).
* **Conversational query rewriting**: follow-ups ("how many parameters does *it* have?") are rewritten into standalone queries before retrieval.

---

## ✨ Key Technical Features

1. **Decoupled Microservice Design**: Streamlit serves exclusively as a UI presentation layer communicating with a FastAPI backend.
2. **Deep-Learning Layout Parsing (Docling)**: Preserves reading order, multi-column continuity, section headings, and tables. Every paragraph keeps its page number and bounding box, so citations point to real pages (and can later be highlighted in the PDF).
3. **High-Density Vector Storage**: Utilizes `BAAI/bge-large-en-v1.5` (1024-dimensional embeddings) paired with isolated per-session FAISS indices to prevent multi-tenant data leakage.
4. **Fault-Tolerant LPU Inference**: Powered by Groq (`openai/gpt-oss-120b` / `llama-3.3-70b-versatile`) wrapped in `tenacity` exponential backoff retries for 429/503 status resilience.
5. **Numbered Source Citations**: The LLM sees each chunk labelled `[S1]`, `[S2]`… with its paper, pages and section, cites them inline, and the API returns the matching sources with page numbers and snippets.
6. **Grounding Heuristic**: A keyword-overlap score (🟢/🟡/🔴) flags answers that drift from the sources. It is a heuristic, not a faithfulness metric; LLM-judged evaluation is on the roadmap.

---

## 🛠️ Tech Stack

* **Backend Framework:** FastAPI (Python 3.12)
* **Frontend UI:** Streamlit (Multi-page dashboard & real-time chat)
* **Document Parsing:** Docling (Structure-aware deep learning parser)
* **Embeddings:** `BAAI/bge-large-en-v1.5` (1024-dim Hugging Face model)
* **Vector Database:** FAISS (Isolated session indices)
* **LLM Provider:** Groq Cloud (`openai/gpt-oss-120b`)
* **Resilience & Testing:** Tenacity (Retries) & Pytest
* **Containerization:** Docker & Docker Compose

---

## 🚀 Quickstart Guide

### 1. Prerequisites

Ensure you have Python 3.12+, Git, and Docker installed.

### 2. Environment Setup

Clone the repository and copy `.env.example` to `.env` in the root directory:

```bash
git clone [https://github.com/your-username/multipdf-agent.git](https://github.com/your-username/multipdf-agent.git)
cd multipdf-agent

```

```bash
cp .env.example .env   # then set GROQ_API_KEY
```

Only `GROQ_API_KEY` is required; every other setting has a default in `backend/app/core/config.py`.

---

### 3. Running Locally (Development Mode)

#### Step A: Set up Virtual Environment & Dependencies

```powershell
# Create & Activate Virtual Environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install Backend & Frontend Requirements
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt

```

#### Step B: Launch FastAPI Backend

```powershell
$env:PYTHONPATH="backend"
uvicorn app.main:app --reload --port 8000

```

#### Step C: Launch Streamlit Frontend (New Terminal Tab)

```powershell
streamlit run frontend/app.py --server.port 8501

```

Access the app at `http://localhost:8501` and the API docs at `http://localhost:8000/docs`.

#### Several users and logs

Several people can use the app at the same time: each upload gets its own session (a random id), and a slow upload or answer for one person does not block the others. Uploads are parsed one at a time (`MAX_CONCURRENT_INGESTIONS=1`) to stay within a laptop's RAM, so a second upload waits until the first one finishes.

Logs go to the console and to `logs/backend.log` (rotating, 3 x 5 MB). Every line carries the request id, which is also returned in the `X-Request-ID` header and shown with errors in the UI, so one user's request can be found among everyone else's. Each answer logs where the time went, for example:

```text
[INFO] [5b2352111fdc] chat session=9958...ced4c rewritten=False broad=False chunks=7 cited=3 refused=False rewrite_ms=0 retrieve_ms=43 llm_ms=2110 total_ms=2167
```

Logs contain metadata only (timings, counts, status codes), never questions, answers or PDF text. Set `LOG_FORMAT=json` for log tools.

---

### 4. Running via Docker Compose

To spin up the entire application stack in isolated containers:

```bash
docker-compose up --build

```

---

## 🧪 Running Automated Tests

Run parser, chunker, RAG and endpoint tests (no API key or model downloads needed):

```bash
cd backend
pytest tests/ -v

```

---

## 🎯 Evaluation

Retrieval is evaluated on [QASPER](https://huggingface.co/datasets/allenai/qasper), questions about NLP papers with evidence paragraphs marked by human annotators. The evaluation uses the app's real pipeline and calls no LLM. Each setting is compared on two separate samples of 30 papers: the test split, and validation-split papers that were not used to make the choice.

Share of questions where the evidence is in the context sent to the LLM (hit@k):

| Retrieval mode | Test (107 questions) | Unseen validation (89 questions) |
| --- | --- | --- |
| Dense only | 82.2% (74-88%) | 73.0% (63-81%) |
| BM25 only | 77.6% (69-84%) | 73.0% (63-81%) |
| **Hybrid (default)** | **85.0% (77-91%)** | **78.7% (69-86%)** |

Answers are graded by a judge LLM from a different model family (`qwen3.8-27b`) against QASPER's human answers, on 28 answerable test questions:

| Measure | Result |
| --- | --- |
| Correct | 85.7% (68-94%) |
| Fully grounded in the retrieved passages | 92.0% (75-98%), none ungrounded |
| Refused although answerable | 10.7% (4-27%) |
| Cited sources that do not exist | 0% |

Ranges in brackets are 95% intervals. The samples are small (tens of questions) because of the free API tier and a CPU-only laptop, and QASPER covers NLP papers only. See [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md) section 11 for what these numbers can and cannot support.

How it works and how to run it: [`eval/README.md`](eval/README.md). Design decisions and the alternatives considered: [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md).

---

## 📊 Analytics & Monitoring

Navigate to the **Analytics** page in the Streamlit sidebar (`pages/1_Analytics.py`) for the current session:

* Questions asked, average grounding score, sources per answer, and how many follow-ups were rewritten.
* Retrieved passages by section group.
* A per-question log with the search query used, papers and pages cited.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
