#!/usr/bin/env python3
import asyncio
import os
import ssl
import psycopg2
from sentence_transformers import SentenceTransformer
from mcp.server import Server
from mcp.types import Tool, TextContent
import mcp.server.stdio
import configparser

ssl._create_default_https_context = ssl._create_unverified_context

config = configparser.ConfigParser()
config.read(os.path.join(os.path.dirname(__file__), 'config.ini'))

DB_CONN = config.get('database', 'connection')
MODEL_NAME = config.get('embedding', 'model')
SERVER_NAME = config.get('mcp', 'server_name')

app = Server(SERVER_NAME)
model = SentenceTransformer(MODEL_NAME)

def get_embedding(text):
    return model.encode(text).tolist()

@app.list_tools()
async def list_tools():
    return [
        Tool(
            name="search_notes",
            description="Semantic search across markdown notes using RAG",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "description": "Number of results", "default": 5}
                },
                "required": ["query"]
            }
        )
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "search_notes":
        query = arguments["query"]
        limit = arguments.get("limit", 5)
        
        embedding = get_embedding(query)
        
        conn = psycopg2.connect(DB_CONN)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT file_path, content, 1 - (embedding <=> %s::vector) as similarity
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding, embedding, limit)
            )
            results = cur.fetchall()
        conn.close()
        
        output = "\n\n".join([f"File: {r[0]}\nSimilarity: {r[2]:.3f}\n{r[1][:500]}..." for r in results])
        return [TextContent(type="text", text=output)]

async def main():
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
