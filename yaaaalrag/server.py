"""MCP server exposing the search_notes tool over stdio.

Stdout carries the MCP protocol, so nothing here may print to it. Use logging instead.
"""

import asyncio
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import mcp.server.stdio
from mcp.server import Server
from mcp.types import CallToolResult, TextContent, Tool, ToolAnnotations

from yaaaalrag import __version__
from yaaaalrag.config import Config
from yaaaalrag.errors import YaaaalragError
from yaaaalrag.search import DEFAULT_LIMIT, MAX_LIMIT, Searcher, format_results

logger = logging.getLogger(__name__)

SEARCH_NOTES = Tool(
    name="search_notes",
    description="Search the user's locally indexed notes and documents. Returns the best matching excerpts, with the "
    "path of the file each came from.",
    inputSchema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "description": "Keywords or a short phrase to search for"},
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_LIMIT,
                "default": DEFAULT_LIMIT,
                "description": "Number of results",
            },
        },
        "required": ["query"],
    },
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
)


def configure_logging(log_file: Path, level: str) -> None:
    """Log to a size-limited file that only the user can read."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    os.close(os.open(log_file, os.O_CREAT | os.O_APPEND, 0o600))
    handler = RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=1, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    package_logger = logging.getLogger("yaaaalrag")
    package_logger.handlers = [handler]
    package_logger.propagate = False
    package_logger.setLevel(level.upper())


def _result(text: str, *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=is_error)


async def call_search_notes(searcher: Searcher, arguments: dict[str, Any]) -> CallToolResult:
    """Run one search_notes call. Failures are returned to the client as tool errors."""
    try:
        # In a thread, so a slow first model load doesn't block protocol messages
        results = await asyncio.to_thread(searcher.search, arguments["query"], arguments.get("limit", DEFAULT_LIMIT))
    except YaaaalragError as e:
        logger.warning("Search refused: %s", e)
        return _result(f"Error: {e}", is_error=True)
    except Exception as e:
        logger.exception("Search failed")
        return _result(f"Error: the search failed ({type(e).__name__}). See the yaaaalrag log.", is_error=True)
    logger.info("Search returned %d results", len(results.hits))
    return _result(format_results(results))


def create_server(config: Config) -> Server:
    """Build the MCP server for a configuration."""
    server: Server = Server(config.server_name, version=__version__)
    searcher = Searcher(config)

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [SEARCH_NOTES]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> CallToolResult:
        if name != SEARCH_NOTES.name:
            return _result(f"Error: unknown tool {name!r}", is_error=True)
        return await call_search_notes(searcher, arguments)

    return server


async def _serve(server: Server) -> None:
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def serve(config: Config) -> None:
    """Run the MCP server until the client disconnects."""
    configure_logging(config.log_file, config.log_level)
    server = create_server(config)
    logger.info("Starting %s %s with the %s backend", config.server_name, __version__, config.backend_type)
    asyncio.run(_serve(server))
