"""
FastAPI interface.

    POST /query        Ask the agent a question (Arabic or English).
    POST /ingest       Index a folder inside data/.
    GET  /health       Liveness probe.
    GET  /ollama/check Is the local Ollama server reachable?
    GET  /config       Current non-secret configuration.

There is no authentication: run it on a trusted machine only.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import build_agent, run_agent
from src.arabic_utils import detect_language
from src.config import get_settings
from src.ingest import run_ingestion_pipeline
from src.llm_factory import check_ollama_connection
from src.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

DATA_ROOT = (Path(__file__).resolve().parents[1] / "data").resolve()
_agent_executor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent_executor
    try:
        _agent_executor = build_agent()
    except Exception as exc:
        logger.error("Failed to initialize agent: %s", exc)
    yield


app = FastAPI(
    title="Agentic RAG API",
    description="Arabic and English retrieval-augmented answering with a tool-using agent.",
    version="2.1.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=4000, description="Question in Arabic or English.")
    reformulate: bool = Field(False, description="Reword the question with the LLM first.")
    with_reasoning: Optional[bool] = Field(None, description="Override ENABLE_REASONING.")


class QueryResponse(BaseModel):
    question: str
    language: str
    answer: str


class IngestRequest(BaseModel):
    data_dir: str = Field("raw", description="Folder inside data/ to index.")


class IngestResponse(BaseModel):
    status: str
    chunks: int


@app.get("/health")
def health():
    return {"status": "ok", "version": app.version, "agent_ready": _agent_executor is not None}


@app.get("/config")
def get_config():
    cfg = get_settings()
    return {
        name: getattr(cfg, name)
        for name in (
            "llm_provider", "ollama_model", "ollama_reasoning_model", "groq_model", "openai_model",
            "embedding_model", "rerank_model", "enable_reasoning", "reasoning_language",
            "normalize_arabic", "chunk_size", "chunk_overlap", "agent_max_iterations",
        )
    }


@app.get("/ollama/check")
def ollama_check():
    return check_ollama_connection()


# Plain "def" endpoints run in a thread pool, so slow model calls do not block the server.
@app.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest):
    if _agent_executor is None:
        raise HTTPException(status_code=503, detail="Agent is not initialized; check the LLM settings.")
    try:
        answer = run_agent(
            query=request.question,
            reformulate=request.reformulate,
            with_reasoning=request.with_reasoning,
            agent_executor=_agent_executor,
        )
    except Exception as exc:
        logger.error("Query failed: %s", exc)
        raise HTTPException(status_code=502, detail="The language model or a tool failed.") from exc
    return QueryResponse(question=request.question, language=detect_language(request.question), answer=answer)


@app.post("/ingest", response_model=IngestResponse)
def ingest_endpoint(request: IngestRequest):
    folder = (DATA_ROOT / request.data_dir).resolve()
    if not folder.is_relative_to(DATA_ROOT):
        raise HTTPException(status_code=400, detail="Only folders inside data/ can be indexed.")
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="No such folder inside data/.")
    return IngestResponse(status="success", chunks=run_ingestion_pipeline(str(folder)))
