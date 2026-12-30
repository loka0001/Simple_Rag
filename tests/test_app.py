"""Offline tests: no model download and no LLM server needed."""
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import api.app as api
from src import retriever
from src.arabic_utils import detect_encoding, detect_language, normalize_arabic_text
from src.ingest import chunk_id
from src.reasoning_chain import _parse_reasoning_response
from src.tools import get_tools, safe_eval


def test_calculator_does_arithmetic():
    assert safe_eval("2 ** 10 + sqrt(144)") == 1036


@pytest.mark.parametrize(
    "attack",
    [
        "().__class__.__bases__[0].__subclasses__()",
        "__import__('os').system('id')",
        "abs.__self__",
        "10 ** 10 ** 10",
        "'a' * 100",
        "round(1, -30000000)",
    ],
)
def test_calculator_refuses_anything_but_arithmetic(attack):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(attack)


def test_tools_build():
    assert [t.name for t in get_tools()] == ["rag_retrieval", "web_search", "wikipedia_search", "calculator"]


def test_arabic_normalisation_and_language():
    assert normalize_arabic_text("الإرْجَاع إلى") == "الارجاع الي"
    assert detect_language("ما هي سياسة الإرجاع؟") == "ar"
    assert detect_language("What is the return policy?") == "en"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "windows-1256"])
def test_encoding_is_detected_from_the_whole_file(tmp_path, encoding):
    text = "a" * 5000 + " سياسة الإرجاع"
    path = tmp_path / "f.txt"
    path.write_bytes(text.encode(encoding))
    assert path.read_text(encoding=detect_encoding(str(path))) == text


def test_chunk_ids_differ_between_files():
    a, b = (Document(page_content="same", metadata={"source": s}) for s in ("a.txt", "b.txt"))
    assert chunk_id(a) != chunk_id(b)
    assert chunk_id(a) == chunk_id(a)


def test_bm25_ranks_the_matching_document_first_and_drops_the_rest():
    docs = ["shipping takes two days", "refunds within 14 days, refunds by card", "warranty covers faults"]
    assert retriever.bm25_rank("refunds days", docs) == [docs[1], docs[0]]
    assert retriever.bm25_rank("unrelated", docs) == []


def test_query_is_normalised_like_the_documents():
    assert retriever.prepare_query("الإرجاع") == "الارجاع"


def test_fusion_prefers_documents_found_by_both():
    assert retriever.reciprocal_rank_fusion([["a", "b"], ["b", "c"]])[0] == "b"


def test_reasoning_parser_skips_thinking_and_clamps_confidence():
    raw = '<think>{"not": "this"}</think>Sure: {"answer": "14 days", "confidence": 7, "reasoning_steps": ["x"],}'
    parsed = _parse_reasoning_response(raw, "q", "en")
    assert parsed.answer == "14 days" and parsed.confidence == 1.0


def test_api_limits_ingestion_to_the_data_folder():
    client = TestClient(api.app)
    assert client.post("/ingest", json={"data_dir": "../.."}).status_code == 400
    assert client.post("/ingest", json={"data_dir": "missing"}).status_code == 404
    assert client.get("/health").json()["status"] == "ok"


def test_api_reports_model_failures_as_502(monkeypatch):
    def fail(**_):
        raise RuntimeError("model offline")

    monkeypatch.setattr(api, "run_agent", fail)
    monkeypatch.setattr(api, "_agent_executor", object())
    response = TestClient(api.app).post("/query", json={"question": "hello there"})
    assert response.status_code == 502


def test_reingesting_an_edited_file_drops_its_old_chunks(tmp_path, monkeypatch):
    import chromadb
    import numpy as np

    from src import ingest

    class FakeEmbedder:
        def __init__(self, *_):
            pass

        def encode(self, texts, **_):
            return np.ones((len(texts), 4))

    monkeypatch.setattr(ingest, "SentenceTransformer", FakeEmbedder)
    collection = chromadb.PersistentClient(path=str(tmp_path)).get_or_create_collection("docs")
    for text in ("returns within 30 days", "returns within 14 days"):
        ingest.index_chunks([Document(page_content=text, metadata={"source": "policy.txt"})], collection)
    assert collection.get()["documents"] == ["returns within 14 days"]
