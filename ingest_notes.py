#!/usr/bin/env python3
import os
import ssl
import psycopg2
from pathlib import Path
from sentence_transformers import SentenceTransformer
import json
import configparser
from rich import print

ssl._create_default_https_context = ssl._create_unverified_context

config = configparser.ConfigParser()
config.read(os.path.join(os.path.dirname(__file__), 'config.ini'))

DIRS = [d.strip() for d in config.get('ingestion', 'directories').strip().split('\n') if d.strip()]
DB_CONN = config.get('database', 'connection')
MODEL_NAME = config.get('embedding', 'model')

model = SentenceTransformer(MODEL_NAME)

def get_embedding(text):
    return model.encode(text).tolist()

def ingest_file(conn, file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    embedding = get_embedding(content[:8000])  # Limit content size
    
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO documents (file_path, content, embedding, metadata) VALUES (%s, %s, %s, %s)",
            (str(file_path), content, embedding, json.dumps({"size": len(content)}))
        )

def main():
    print(f"Connecting to {DB_CONN}")
    conn = psycopg2.connect(DB_CONN)
    
    print(f"Ingesting nodes from:\n{'\n'.join(DIRS)}")
    for directory in DIRS:
        for md_file in Path(directory).rglob("*.md"):
            print(f"Ingesting {md_file}")
            ingest_file(conn, md_file)
            conn.commit()
    
    conn.close()

if __name__ == "__main__":
    main()
