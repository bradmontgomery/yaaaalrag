#!/usr/bin/env python3
import asyncio
import os
import psycopg2
import pickle
import logging
from mcp.server import Server
from mcp.types import Tool, TextContent
import mcp.server.stdio
import configparser

config = configparser.ConfigParser()
config.read(os.path.join(os.path.dirname(__file__), "config.ini"))

DB_CONN = config.get("database", "connection")
SERVER_NAME = config.get("mcp", "server_name")
VECTORIZER_PATH = os.path.join(
    os.path.dirname(__file__), config.get("embedding", "vectorizer_path")
)
LOG_FILE = config.get("logging", "log_file")

# Configure logging
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

logger.info(f"Starting MCP RAG server: {SERVER_NAME}")
logger.info(f"Database connection: {DB_CONN}")
logger.info(f"Vectorizer path: {VECTORIZER_PATH}")

app = Server(SERVER_NAME)


class RagServer:
    vectorizer = None

    def get_embedding(self, text):
        if self.vectorizer is None:
            try:
                with open(VECTORIZER_PATH, "rb") as f:
                    self.vectorizer = pickle.load(f)
                logger.info("Vectorizer loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load vectorizer: {e}")
                raise
        return self.vectorizer.transform([text]).toarray()[0].tolist()


    @app.list_tools()
    async def list_tools(self):
        logger.info("list_tools called")
        return [
            Tool(
                name="search_notes",
                description="Semantic search across markdown notes using RAG",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "limit": {
                            "type": "integer",
                            "description": "Number of results",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            )
        ]


    @app.call_tool()
    async def search_notes(self, name: str, arguments: dict):
        logger.info(f"call_tool invoked: {name} with args: {arguments}")
        if name == "search_notes":
            query = arguments["query"]
            limit = arguments.get("limit", 5)

            logger.info(f"Searching for: {query} (limit: {limit})")
            
            try:
                embedding = self.get_embedding(query)
                
                with psycopg2.connect(DB_CONN) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT file_path, content, 1 - (embedding <=> %s::vector) as similarity
                            FROM documents
                            ORDER BY embedding <=> %s::vector
                            LIMIT %s
                            """,
                            (embedding, embedding, limit),
                        )
                        results = cur.fetchall()

                logger.info(f"Found {len(results)} results")
                
                if not results:
                    return [TextContent(type="text", text="No results found")]
                
                output = "\n\n".join(
                    [
                        f"File: {r[0]}\nSimilarity: {r[2]:.3f}\n{r[1][:500]}{('...' if len(r[1]) > 500 else '')}"
                        for r in results
                    ]
                )
                return [TextContent(type="text", text=output)]
            except Exception as e:
                logger.error(f"Error during search: {e}")
                return [TextContent(type="text", text=f"Error: {str(e)}")]


    async def main(self):
        logger.info("Starting stdio server")
        try:
            async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
                logger.info("Server initialized, running...")
                await app.run(
                    read_stream, write_stream, app.create_initialization_options()
                )
        except Exception as e:
            logger.error(f"Server error: {e}")
            raise

if __name__ == "__main__":
    logger.info("MCP RAG server starting...")
    server = RagServer()
    asyncio.run(server.main())
