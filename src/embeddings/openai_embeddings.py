import ast
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parents[2]

CHUNKS_CSV_PATH = BASE_DIR / "data" / "chunked_data" / "recursive_chunks.csv"
EMBEDDINGS_DIR = BASE_DIR / "data" / "embeddings"
OUTPUT_CSV_PATH = EMBEDDINGS_DIR / "recursive_openai_embeddings.csv"

EMBEDDINGS_MODEL = "text-embedding-3-small"

load_dotenv()

client = OpenAI()

def get_openai_embedding(text):
    """
    Convert text into embedding vector using OpenAI
    """
    response = client.embeddings.create(
        model=EMBEDDINGS_MODEL,
        input= str(text)
    )
    
    return response.data[0].embedding


def generate_embeddings():
    """Generate OpenAI embedding for recursive Chunks
    """
    
    EMBEDDINGS_DIR.mkdir(parents=True,exist_ok=True)
    
    chunks_df = pd.read_csv(CHUNKS_CSV_PATH)
    
    embeddings =[]
    
    for index, row in chunks_df.iterrows():
        chunk_text = row["Chunk_Text"]
        
        print(f"Generating embedding {index + 1}/{len(chunks_df)}")
        
        embedding = get_openai_embedding(chunk_text)
        
        embeddings.append(embedding)
        
        time.sleep(0.1)
        
    chunks_df["Embedding"]=embeddings
    
    chunks_df.to_csv(
        OUTPUT_CSV_PATH,
        index=False,
        encoding="utf-8"
    )
    
    print("OpenAI embeddings generated successfully.")
    print(f"Saved at: {OUTPUT_CSV_PATH}")
    
if __name__ == "__main__":
    generate_embeddings()