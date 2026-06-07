import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

RAW_PDF_DIR = "data/raw_pdfs"
EXTRACTED_TEXT_DIR = "data/extracted_text"
CLEANED_TEXT_DIR = "data/cleaned_text"
CHUNKS_DIR = "data/chunks"

CHROMA_DB_DIR = "chroma_db"

MAIN_COLLECTION_NAME = "insurance_policy_collection"
CACHE_COLLECTION_NAME = "semantic_cache_collection"

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"

TOP_K = 10
RERANK_TOP_K = 3
CACHE_THRESHOLD = 0.2