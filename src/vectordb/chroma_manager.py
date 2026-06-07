import ast 
from pathlib import Path

import chromadb
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

EMBEDDINGS_CSV_PATH = (
    BASE_DIR/"data"/"embeddings"/"recursive_openai_embeddings.csv"
)

CHROMA_DB_DIR = BASE_DIR/"chroma_db"

MAIN_COLLECTION_NAME = "insurance_policy_collection"

def convert_embedding_string_to_list(embedding):
    """
    Convert embedding stored as string in CSV into Python list
    """
    if isinstance(embedding,list):
        return embedding
    return ast.literal_eval(embedding)


def create_chroma_collection():
    """
    Store chunks, embeddings, and metadata inside ChromaDB
    """
    
    df = pd.read_csv(EMBEDDINGS_CSV_PATH)
    
    print(f"Total chunks loaded: {len(df)}")
    
    client =chromadb.PersistentClient(
        path=str(CHROMA_DB_DIR)
    )
    
    collection= client.get_or_create_collection(
        name=MAIN_COLLECTION_NAME
    )
    
    ids=[]
    documents=[]
    embeddings=[]
    metadatas=[]
    
    for _, row in df.iterrows():
        ids.append(str(row["Chunk_ID"]))
        
        documents.append(str(row["Chunk_Text"]))
        
        embeddings.append(
            convert_embedding_string_to_list(row["Embedding"])
        )
        
        metadata=ast.literal_eval(row["Metadata"])
        
        metadatas.append(metadata)
        
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
        
    )
    
    print("Chunks successfully added to ChromaDB.")
    print(f"Collection name: {MAIN_COLLECTION_NAME}")
    print(f"ChromaDB saved at: {CHROMA_DB_DIR}")
    print(f"Total records in collection: {collection.count()}")
    
if __name__=="__main__":
    create_chroma_collection()