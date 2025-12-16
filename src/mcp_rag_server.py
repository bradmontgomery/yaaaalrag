#!/usr/bin/env python3
import asyncio
import os
import psycopg2
import pickle
import logging
from mcp.server import Server
from mcp.types import Tool, TextContent, CallToolResult
import mcp.server.stdio
import configparser

config = configparser.ConfigParser()
config.read(os.path.join(os.path.dirname(__file__), "..", "config.ini"))

DB_CONN = config.get("database", "connection")
SERVER_NAME = config.get("mcp", "server_name")
VECTORIZER_PATH = os.path.join(
    os.path.dirname(__file__), "..", config.get("embedding", "vectorizer_path")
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


vectorizer = None


def get_embedding(text):
    global vectorizer  # NOQA: Yeah, I know & I don't care.
    if vectorizer is None:
        try:
            with open(VECTORIZER_PATH, "rb") as f:
                vectorizer = pickle.load(f)
            logger.info("Vectorizer loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load vectorizer: {e}")
            raise
    return vectorizer.transform([text]).toarray()[0].tolist()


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
        query = arguments["query"]  # NOQA: It's fine.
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
                return CallToolResult(
                    content=[TextContent(type="text", text="No results found")]
                )

            output = "\n\n".join(
                [
                    f"File: {r[0]}\nSimilarity: {r[2]:.3f}\n{r[1][:500]}{('...' if len(r[1]) > 500 else '')}"
                    for r in results
                ]
            )
            return CallToolResult(content=[TextContent(type="text", text=output)])
        except Exception as e:
            logger.error(f"Error during search: {e}")
            return CallToolResult(
                content=[TextContent(type="text", text=f"Error: {str(e)}")]
            )


async def async_main():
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


def main():
    """Sync wrapper for script entry point"""
    logger.info("MCP RAG server starting...")
    asyncio.run(async_main())


async def async_main():
    logger.info("Starting stdio server")
    try:
        async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
            await app.run(
                read_stream, write_stream, app.create_initialization_options()
            )
    except Exception as e:
        logger.error(f"Server error: {e}")
        raise


if __name__ == "__main__":
    main()
