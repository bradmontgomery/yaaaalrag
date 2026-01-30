#!/usr/bin/env python3
import asyncio
import configparser
import logging
from pathlib import Path

import mcp.server.stdio
import psycopg2
from mcp.server import Server
from mcp.types import CallToolResult, TextContent, Tool

from yaaaalrag.embeddings import load_embedder

logger = logging.getLogger(__name__)

# Load configuration
config = configparser.ConfigParser()
config_path = Path.home() / ".yaaaalrag" / "config.ini"

# Only read config if file exists (allows tests to mock before import)
if config_path.exists():
    config.read(config_path)
    DB_CONN = config.get("database", "connection")
    SERVER_NAME = config.get("mcp", "server_name")
    EMBEDDER_MODEL = config.get("embedding", "model", fallback="tfidf")
    EMBEDDER_PATH = Path.home() / ".yaaaalrag" / config.get("embedding", "vectorizer_path")
    LOG_FILE = config.get("logging", "log_file")
else:
    # Default values for testing
    DB_CONN = "dbname=notes_rag"
    SERVER_NAME = "notes-rag"
    EMBEDDER_MODEL = "tfidf"
    EMBEDDER_PATH = Path.home() / ".yaaaalrag" / "vectorizer.pkl"
    LOG_FILE = "/tmp/yaaaalrag.log"


# Configure logging
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger.debug(f"Loading configuration from: {config_path}")
logger.info(f"Starting MCP RAG server: {SERVER_NAME}")
logger.info(f"Database connection: {DB_CONN}")
logger.info(f"Embedder model: {EMBEDDER_MODEL}")
logger.info(f"Embedder path: {EMBEDDER_PATH}")

app = Server(SERVER_NAME)


embedder = None


def get_embedding(text: str) -> list[float]:
    """Get embedding for text using configured embedder.

    Args:
        text: Text to embed

    Returns:
        List of floats representing the embedding

    Raises:
        RuntimeError: If embedder fails to load or embed
    """
    global embedder  # noqa: PLW0603
    if embedder is None:
        try:
            embedder = load_embedder(EMBEDDER_MODEL, EMBEDDER_PATH)
            logger.info(f"Embedder ({EMBEDDER_MODEL}) loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedder: {e}")
            raise
    return embedder.embed(text)


@app.list_tools()
async def list_tools():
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
async def search_notes(name: str, arguments: dict) -> CallToolResult | None:
    logger.info(f"call_tool invoked: {name} with args: {arguments}")
    if name == "search_notes":
        query = arguments["query"]  # noqa: RUF100
        limit = arguments.get("limit", 5)

        logger.info(f"Searching for: {query} (limit: {limit})")

        try:
            embedding = get_embedding(query)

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
                return CallToolResult(content=[TextContent(type="text", text="No results found")])

            output = "\n\n".join(
                [
                    f"File: {r[0]}\nSimilarity: {r[2]:.3f}\n{r[1][:500]}{('...' if len(r[1]) > 500 else '')}"
                    for r in results
                ]
            )
            return CallToolResult(content=[TextContent(type="text", text=output)])
        except Exception as e:
            logger.error(f"Error during search: {e}")
            return CallToolResult(content=[TextContent(type="text", text=f"Error: {str(e)}")])


async def async_main():
    logger.info("Starting stdio server")
    try:
        async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
            logger.info("Server initialized, running...")
            await app.run(read_stream, write_stream, app.create_initialization_options())
    except Exception as e:
        logger.error(f"Server error: {e}")
        raise


def main():
    """Sync wrapper for script entry point"""
    logger.info("MCP RAG server starting...")
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
