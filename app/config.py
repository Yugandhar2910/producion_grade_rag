
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent


DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "raw"

PROCESSED_DIR = DATA_DIR / "processed"

PARENTS_DIR = PROCESSED_DIR / "parents"

FAISS_DIR = PROCESSED_DIR / "faiss"

BM25_DIR = PROCESSED_DIR / "bm25"


# ============================================================
# SOURCE FILE
# ============================================================

PDF_PATH = (
    RAW_DIR / "Artificial_intelligence.pdf"
)


# ============================================================
# PERSISTED FILES
# ============================================================

PARENT_FILE = (
    PARENTS_DIR / "parents.jsonl"
)

FAISS_INDEX_FILE = (
    FAISS_DIR / "index.faiss"
)

CHILD_FILE = (
    FAISS_DIR / "child_documents.jsonl"
)

BM25_CORPUS_FILE = (
    BM25_DIR / "tokenized_documents.json"
)


# ============================================================
# CHUNKING CONFIGURATION
# ============================================================

PAGES_PER_PARENT = 3

CHILD_CHUNK_SIZE = 1000

CHILD_CHUNK_OVERLAP = 150


# ============================================================
# EMBEDDING CONFIGURATION
# ============================================================

EMBEDDING_MODEL_NAME = (
    "BAAI/bge-base-en-v1.5"
)


# ============================================================
# RERANKER CONFIGURATION
# ============================================================

RERANKER_MODEL_NAME = (
    "BAAI/bge-reranker-base"
)


# ============================================================
# GEMINI CONFIGURATION
# ============================================================

GEMINI_MODEL_NAME = (
    "gemini-2.5-flash"
)


# ============================================================
# RETRIEVAL CONFIGURATION
# ============================================================

CANDIDATE_K = 20

TOP_K = 5

RRF_K = 60
