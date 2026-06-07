import ast
import hashlib
from pathlib import Path

import chromadb
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parents[2]

CHROMA_DB_DIR = BASE_DIR/"chroma_db"

MAIN_COLLECTION_NAME = "insurance_policy_collection"
CACHE_COLLECTION_NAME ="semantic_cache_collection"

EMBEDDING_MODEL = "text-embedding-3-small"

TOP_K = 10
CACHE_THRESHOLD =0.2

load_dotenv()

openai_client =OpenAI()

def get_openai_embedding(text):
    """Convert user query into OpenAI embedding
    """
    
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=str(text)
    )
    
    return response.data[0].embedding

def get_chroma_collection():
    # load chromadb main collection and cache collection
    chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_DB_DIR)
    )
    
    main_collection =chroma_client.get_collection(
        name=MAIN_COLLECTION_NAME
    )
    
    cache_collection= chroma_client.get_or_create_collection(
        name=CACHE_COLLECTION_NAME
    )
    
    return main_collection,cache_collection

def create_query_id(query):
    # create unique ID for query
    
    return hashlib.md5(query.encode("utf-8")).hexdigest()

def results_to_dataframe(results):
    # Convert ChromaDB results into DataFrame
    
    result_dict = {
        "IDs":results["ids"][0],
        "Documents":results["documents"][0],
        "Distance":results["distances"][0],
        "Metadata":results["metadatas"][0]
        
    }