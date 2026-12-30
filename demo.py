"""Index data/raw into a temporary store and search it in both languages. No LLM needed."""
import logging
import os
import tempfile

os.environ["CHROMA_PERSIST_DIR"] = tempfile.mkdtemp()
os.environ.setdefault("CHUNK_SIZE", "80")  # the sample files are short
os.environ.setdefault("CHUNK_OVERLAP", "10")
logging.basicConfig(level=logging.ERROR)

from src.ingest import run_ingestion_pipeline  # noqa: E402
from src.retriever import retrieve  # noqa: E402

QUESTIONS = [
    "How long do I have to return an item?",
    "متى يصلني المبلغ المسترد؟",
    "Is water damage covered by the warranty?",
]

print("Indexed chunks:", run_ingestion_pipeline("data/raw"))
for question in QUESTIONS:
    best = retrieve(question, top_k=1)[0]
    print(f"\n> {question}\n  {' '.join(best.split()[:22])} …")
