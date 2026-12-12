# RAGLab — Comparative RAG Evaluation Workbench

A full-stack AI research workbench for comparing three Retrieval-Augmented Generation (RAG) architectures — **Vector RAG**, **Hierarchical RAG**, and **Page-Indexed RAG** — under identical answer-generation conditions, groundedness constraints, and multi-judge evaluation metrics.

---

## 1. System Architecture

All three retrieval engines implement a shared [`BaseRetriever`](backend/app/retrieval/base.py) contract (`build_index` and `retrieve`) returning ranked, 1-based page-mapped contexts within a common `MAX_CONTEXT_TOKENS` budget (`3000` tokens via `tiktoken`):

| Architecture | Indexing Pipeline | Retrieval Pipeline | Local Embeddings / LLM |
| --- | --- | --- | --- |
| **Vector RAG** | Fixed overlapping chunking (`1000` chars, `200` overlap) + L2-normalized local embeddings + `faiss.IndexFlatIP` | Top-K cosine similarity search (`k = 5`) | `sentence-transformers/all-MiniLM-L6-v2` on CPU (never Groq) |
| **Hierarchical RAG** | PDF TOC / PyMuPDF font-size + numbered heading extraction → parent sections summarized via Groq (`<= 60` words) + paragraph leaf units → two `IndexFlatIP` indexes | Stage 1: top-`m` (`3`) parent section summaries → Stage 2: top-`k` (`5`) child leaves restricted to selected parents | Local `all-MiniLM-L6-v2` + Groq (`openai/gpt-oss-20b` for summaries) |
| **Page-Indexed RAG** | Hosted PageIndex tree construction (`mode="cloud"`) → normalized tree saved locally with text sliced strictly from our stored PDF copy | Compressed tree (`<= 60`-word node summaries) navigated via Groq JSON-mode tree search (`<= 4` nodes, invalid node IDs discarded + 1 retry + deterministic fallback) | PageIndex Hosted API (tree) + Groq (`openai/gpt-oss-20b` for tree search) |

### Shared Answer Generation & Grounding Contract
Every architecture passes retrieved contexts into [`AnswerGenerator`](backend/app/retrieval/answer_generator.py) using the **same Groq model, prompt, and parameters**:
- Model: `GROQ_GENERATION_MODEL` (`openai/gpt-oss-20b`)
- Temperature: `0.0`, `max_tokens: 1024`
- Prompt-injection defense: retrieved document text is delimited with `<<<DOCUMENT_DATA_START>>>` / `<<<DOCUMENT_DATA_END>>>` and untrusted-data system instructions.
- Strict grounding rules: answer ONLY from retrieved context, cite pages inline (`[p. N]` or `[pp. N-M]`), and explicitly admit insufficient evidence when context lacks support.

### Persistence (SQLite)
All application state is persisted in SQLite (`data/app.db`) with foreign-key constraints and WAL mode:
- `documents`, `document_pages` (1-based page texts)
- `index_records` (per-document, per-architecture `queued`/`processing`/`completed`/`failed` state, build latency, artifact path)
- `queries`, `answers`, `context_items` (retrieval/generation/total latency, prompt/completion/total tokens, cited & retrieved pages)
- `eval_runs`, `eval_scores` (benchmark metadata, repetitions, 4 LLM judge scores, page P/R/F1, citation accuracy, operational costs, LangSmith run IDs)

---

## 2. Project Structure

```text
Major_Project/
├── .env.example
├── docker-compose.yml
├── README.md
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py                     # FastAPI factory, CORS, lifespan, error handlers
│   │   ├── api/                        # Health, Documents, Query/Compare, History, Dashboard, Eval routes
│   │   ├── benchmarks/                 # attention-rag-benchmark-v1 (30 questions, 10 categories)
│   │   ├── core/                       # Settings, typed AppError exceptions, secret-redacting logging
│   │   ├── db/                         # SQLite connection, DDL schema, migrations, repositories
│   │   ├── llm/                        # Shared Groq OpenAI-compatible client with bounded backoff
│   │   ├── pdf/                        # Magic-byte/size/page validation, PyMuPDF extraction, text cleaning
│   │   ├── retrieval/                  # BaseRetriever, Vector, Hierarchical, PageIndex, AnswerGenerator
│   │   ├── schemas/                    # Pydantic v2 domain & API schemas
│   │   └── services/                   # IndexingService, QueryService, DashboardService, EvalService, LangSmith
│   ├── scripts/
│   │   └── run_benchmark.py            # CLI benchmark runner (indexing + LangSmith sync + 3-rep eval)
│   └── tests/                          # Pytest backend, security, and safety test suites
└── frontend/
    ├── Dockerfile
    ├── nginx.conf                      # SPA fallback + /api reverse proxy
    ├── package.json
    ├── vite.config.ts
    └── src/
        ├── App.tsx                     # Sidebar layout & active document context
        ├── services/api.ts             # Centralized FastAPI client + XHR upload progress
        ├── types/api.ts                # TypeScript domain contracts
        ├── components/                 # Reusable Card, StatusBadge, States, AnswerResultCard, Sidebar
        └── pages/                      # Dashboard, Documents, Compare RAG, Evaluation, History
```

---

## 3. Environment Variables

Copy `.env.example` to `.env` and populate your API keys (`.env` is gitignored):

| Variable | Default | Description |
| --- | --- | --- |
| `APP_ENV` | `development` | `development`, `test`, or `production` |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `CORS_ORIGINS` | `http://localhost:5173,...` | Comma-separated allowed CORS origins |
| `DATABASE_PATH` | `./data/app.db` | SQLite database file path (resolved relative to repo root) |
| `UPLOAD_DIR` | `./data/uploads` | Stored PDF directory outside web root |
| `INDEX_DIR` | `./data/indexes` | Persisted FAISS & PageIndex tree directory |
| `MAX_UPLOAD_SIZE_MB` | `50` | Max PDF file size in MB |
| `MAX_UPLOAD_PAGES` | `250` | Max PDF page count |
| `GROQ_API_KEY` | *(required)* | Groq API key (`gsk_...`) |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible Groq endpoint |
| `GROQ_GENERATION_MODEL` | `openai/gpt-oss-20b` | Shared answer generation & retrieval LLM |
| `GROQ_JUDGE_MODEL` | `openai/gpt-oss-120b` | Separate LLM-as-a-judge evaluation model |
| `GENERATION_TEMPERATURE` | `0.0` | Shared generation temperature |
| `GENERATION_MAX_TOKENS` | `1024` | Shared generation max tokens |
| `MAX_CONTEXT_TOKENS` | `3000` | Shared `tiktoken` retrieval budget across all 3 engines |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local CPU embedding model |
| `PAGEINDEX_MODE` | `hosted` | `hosted` (maps to SDK `"cloud"`) or `self_hosted` (`"local"`) |
| `PAGEINDEX_API_KEY` | *(required for PageIndex)* | Hosted PageIndex API key |
| `LANGSMITH_API_KEY` | *(optional/required for LS)* | LangSmith API key (`lsv2_...`) |
| `LANGSMITH_PROJECT` | `rag-comparative-eval` | LangSmith project / experiment prefix |
| `LANGSMITH_ENDPOINT` | `https://api.smith.langchain.com` | LangSmith API URL (`https://eu.api.smith.langchain.com` for EU) |

---

## 4. Model, PageIndex & LangSmith Integration

### Model Configuration
- **Generation & Retrieval Reasoning**: `openai/gpt-oss-20b` via Groq OpenAI-compatible API (`temperature=0.0`).
- **Evaluation Judge**: `openai/gpt-oss-120b` via Groq JSON mode (`temperature=0.0`, `response_format={"type": "json_object"}`).
- **Local Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, L2-normalized on CPU).

### PageIndex Integration Boundaries
- PageIndex Hosted API (`PageIndexClient(..., mode="cloud")`) is used **only** for hierarchical tree construction (`submit_document`, `is_retrieval_ready`, `get_tree`).
- PageIndex's own chat endpoint is **never** used.
- Tree navigation runs through `GroqClient` over compressed node summaries (`<= 60` words), and retrieved passage text is always sliced from our own locally extracted 1-based PDF pages.

### LangSmith Evaluation Framework (`attention-rag-benchmark-v1`)
- **Dataset**: 30 questions across 10 categories (3 questions each):
  `Simple factual`, `Definition-based`, `Numerical / data extraction`, `Section-specific`, `Multi-section`, `Comparative`, `Multi-hop reasoning`, `Context-dependent`, `Page-specific`, `Distributed information`.
- **4 LLM-as-a-Judge Evaluators** (`0.0`–`1.0` JSON scores, `temperature=0.0`):
  1. Answer Correctness (vs reference answer)
  2. Answer Relevance (to question)
  3. Groundedness / Faithfulness (against retrieved context)
  4. Retrieval Relevance (context vs question)
- **Deterministic Retrieval & Operational Metrics**:
  - Page-level Precision, Recall, and F1 (retrieved pages vs gold pages)
  - Citation Accuracy (inline cited pages grounded in retrieved & gold pages)
  - Retrieval latency, total response time, input/output tokens, indexing time, and disk storage bytes
  - Multi-repetition (`repetitions=3`) mean and standard deviation across architectures and categories

---

## 5. REST API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health`, `/api/health` | Service readiness, DB check, non-secret config summary |
| `POST` | `/api/documents/upload` | Validate PDF, store safely, extract 1-based pages, queue indexes |
| `GET` | `/api/documents` | List uploaded documents |
| `GET` | `/api/documents/{id}` | Fetch single document metadata |
| `GET` | `/api/documents/{id}/pages` | Inspect 1-based extracted page text |
| `GET` | `/api/documents/{id}/indexes` | Get independent status for Vector, Hierarchical, PageIndex |
| `POST` | `/api/documents/{id}/index` | Trigger background or synchronous indexing (`architectures`, `background`) |
| `DELETE` | `/api/documents/{id}` | Delete document, stored PDF, indexes, and DB records |
| `POST` | `/api/query` | Run single-architecture QA |
| `POST` | `/api/compare` | Run parallel 3-way comparison (`ThreadPoolExecutor`) |
| `GET` | `/api/history` | List persisted queries with answers, contexts, and attached eval scores |
| `GET` | `/api/history/{query_id}` | Fetch single persisted query detail |
| `GET` | `/api/dashboard/metrics` | Real aggregated metrics (`?document_id=&eval_run_id=`) |
| `GET` | `/api/evaluations/benchmarks/attention-v1` | Fetch the 30-question, 10-category benchmark catalog |
| `POST` | `/api/evaluations/benchmarks/attention-v1/sync-langsmith` | Upload/sync dataset to LangSmith |
| `POST` | `/api/evaluations/run` | Execute evaluation (`repetitions`, `use_langsmith`) |
| `GET` | `/api/evaluations` | List evaluation runs |
| `GET` | `/api/evaluations/{eval_run_id}` | Fetch run details and per-question scores |

---

## 6. Local Development & Benchmark Execution

### Backend Setup
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api` and `/health` to `http://127.0.0.1:8000`.

### Running Tests
```powershell
# Backend (unit, integration, security, and safety suites)
cd backend
.\.venv\Scripts\python.exe -m pytest tests -v

# Frontend (Vitest + React Testing Library + TypeScript build)
cd frontend
npm test
npm run build
```

### Running the Benchmark CLI
```powershell
cd backend
.\.venv\Scripts\python.exe scripts/run_benchmark.py --document-id <DOC_UUID> --repetitions 3
```
Use `--one-per-category` for a 10-question (all 10 categories) × 3-repetition run when operating under Groq free-tier rate limits (`8,000 TPM` / `1,000 RPD`), or `--no-langsmith` to persist locally in SQLite without LangSmith dataset tracing.

---

## 7. Docker Compose Deployment

1. Ensure `.env` exists in the repository root with valid API keys.
2. Build and start both containers with persistent Docker volumes (`rag_sqlite`, `rag_uploads`, `rag_indexes`):
```bash
docker compose up --build -d
```
3. Access the UI at `http://localhost:5173` and the FastAPI docs at `http://localhost:8000/docs`.
4. Stop containers while preserving SQLite, PDFs, and indexes:
```bash
docker compose down
```
