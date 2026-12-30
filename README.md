# Agentic RAG: Arabic and English, with local models

[![ci](https://github.com/loka0001/Simple_Rag/actions/workflows/ci.yml/badge.svg)](https://github.com/loka0001/Simple_Rag/actions/workflows/ci.yml)

Ask questions about your own documents in Arabic or English. An agent searches them (and, if needed, the web), then explains how it reached the answer. It can run entirely on your machine with [Ollama](https://ollama.com).

![Arabic and English questions matched to the right passage of the sample documents](docs/retrieval.png)

The last question is in English and is answered from the Arabic file: the embeddings work across both languages.

## Why

Many retrieval demos assume English. Arabic text arrives in different encodings, with or without diacritics, and with several spellings of the same letter. If documents and questions are not normalised the same way, search misses answers that are there.

## How it works

```mermaid
flowchart LR
  D[txt / pdf / docx / csv] --> N[Detect encoding<br/>normalise Arabic] --> C[Chunk] --> S[(ChromaDB)]
  Q[Question] --> A[ReAct agent]
  A --> T1[Search documents]
  A --> T2[Web / Wikipedia]
  A --> T3[Calculator]
  T1 --> V[Vector search] --> F[Rank fusion]
  T1 --> K[BM25] --> F
  F --> R[Cross-encoder rerank] --> A
  A --> E[Reasoning trace + answer]
```

- **Hybrid search:** multilingual embeddings plus an in-process BM25 keyword index, merged with reciprocal rank fusion, then reranked by a multilingual cross-encoder.
- **Arabic:** UTF-8, Windows-1256 and ISO-8859-6 files; diacritics and alef forms are normalised in both documents and questions. Stored passages are shown in this normalised form.
- **Reasoning trace:** steps, answer and a confidence value. The confidence is the model's own estimate, not a measured probability.
- **Safety:** the calculator parses arithmetic instead of calling `eval`, and `/ingest` only reads folders inside `data/`.

## Run it

Python 3.10 to 3.12. The first run downloads the embedding and reranking models.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python demo.py                                    # search only, no LLM needed
```

For answers, start Ollama and pull the models:

```bash
ollama pull llama3 && ollama pull deepseek-r1:8b
cp .env.example .env
uvicorn api.app:app                               # http://127.0.0.1:8000/docs
```

Put your files in `data/raw/`, then:

```bash
curl -X POST localhost:8000/ingest -H "Content-Type: application/json" -d '{"data_dir": "raw"}'
curl -X POST localhost:8000/query  -H "Content-Type: application/json" -d '{"question": "ما هي سياسة الإرجاع؟"}'
```

To use Groq or OpenAI instead, set `LLM_PROVIDER` and the key in `.env`.

| Endpoint | Purpose |
|---|---|
| `POST /query` | Ask the agent |
| `POST /ingest` | Index a folder inside `data/` |
| `GET /health`, `/config`, `/ollama/check` | Status |

The API has no authentication, so keep it on your own machine.

## Test

```bash
pip install pytest httpx
pytest
```

The tests run offline and need no models or LLM. They cover the calculator's limits, Arabic normalisation and encodings, BM25 and fusion, parsing of model replies, and API errors. CI runs them with a lint check.

## License

[MIT](LICENSE). The sample documents in `data/raw/` are made up.
