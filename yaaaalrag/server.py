#!/usr/bin/env python3
import asyncio
import configparser
import logging
from pathlib import Path

import mcp.server.stdio
from mcp.server import Server
from mcp.types import CallToolResult, TextContent, Tool

from yaaaalrag.backends import get_backend
from yaaaalrag.embeddings import load_embedder

logger = logging.getLogger(__name__)

# Load configuration
_config = configparser.ConfigParser()
config_path = Path.home() / ".yaaaalrag" / "config.ini"

# Only read config if file exists (allows tests to mock before import)
if config_path.exists():
    _config.read(config_path)
    BACKEND_TYPE = _config.get("database", "backend", fallback="sqlite")
    SERVER_NAME = _config.get("mcp", "server_name")
    EMBEDDER_MODEL = _config.get("embedding", "model", fallback="tfidf")
    EMBEDDER_PATH = Path.home() / ".yaaaalrag" / _config.get("embedding", "vectorizer_path")
    LOG_FILE = _config.get("logging", "log_file")
else:
    # Default values for testing
    BACKEND_TYPE = "sqlite"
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
logger.info(f"Backend type: {BACKEND_TYPE}")
logger.info(f"Embedder model: {EMBEDDER_MODEL}")
logger.info(f"Embedder path: {EMBEDDER_PATH}")

app = Server(SERVER_NAME)


embedder = None
_backend = None


def get_backend_instance():
    """Lazy-load database backend.

    Returns:
        Database backend instance
    """
    global _backend  # noqa: PLW0603
    if _backend is None:
        from yaaaalrag.config import Config

        cfg = Config(config_path)
        _backend = get_backend(BACKEND_TYPE, cfg)
        logger.info(f"Backend ({BACKEND_TYPE}) loaded successfully")
    return _backend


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
            description="Semantic search across ingested documents using RAG",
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
        query = arguments["query"]
        limit = arguments.get("limit", 5)

        logger.info(f"Searching for: {query} (limit: {limit})")

        try:
            embedding = get_embedding(query)

            backend = get_backend_instance()
            conn = backend.connect()
            try:
                results = backend.search(conn, embedding, limit)
            finally:
                backend.close(conn)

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
