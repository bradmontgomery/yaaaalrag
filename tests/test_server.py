"""Tests for the MCP server, including a real client talking to a real subprocess."""

import logging
import stat
import sys
import threading

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session

from yaaaalrag import server as server_module
from yaaaalrag.search import Searcher, format_results
from yaaaalrag.server import configure_logging, create_server


@pytest.fixture(autouse=True)
def restore_logging():
    logger = logging.getLogger("yaaaalrag")
    saved = logger.handlers, logger.propagate, logger.level
    yield
    for handler in logger.handlers:
        if handler not in saved[0]:
            handler.close()
    logger.handlers, logger.propagate = saved[0], saved[1]
    logger.setLevel(saved[2])


async def test_over_stdio_like_a_real_client(project):
    project.ingest()
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "yaaaalrag", "serve", "--config", str(project.config_path)]
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        [tool] = (await client.list_tools()).tools
        assert tool.name == "search_notes"
        assert tool.annotations.readOnlyHint

        result = await client.call_tool("search_notes", {"query": "sourdough"})
        assert not result.isError
        assert result.content[0].text == format_results(Searcher(project.config).search("sourdough"))

        # The server must pick up an ingest that happens while it's running
        project.write("animals.md", "aardvark badger capybara dingo elephant")
        project.ingest()
        result = await client.call_tool("search_notes", {"query": "capybara"})
        assert "animals.md" in result.content[0].text


async def call(project, name, arguments):
    async with create_connected_server_and_client_session(create_server(project.config)) as client:
        result = await client.call_tool(name, arguments)
        return result.isError, result.content[0].text


async def test_expected_failures_are_tool_errors_with_advice(project):
    is_error, text = await call(project, "search_notes", {"query": "bread"})
    assert is_error
    assert "yaaaalrag ingest" in text


async def test_unexpected_failures_do_not_leak_details(project, monkeypatch, caplog):
    def fail(self, query, limit):
        raise RuntimeError("password=hunter2")

    monkeypatch.setattr(Searcher, "search", fail)
    is_error, text = await call(project, "search_notes", {"query": "bread"})
    assert is_error
    assert "RuntimeError" in text
    assert "hunter2" not in text
    assert "hunter2" in caplog.text


@pytest.mark.parametrize("arguments", [{}, {"query": ""}, {"query": "x", "limit": 0}, {"query": "x", "limit": 51}])
async def test_invalid_arguments_are_rejected(project, arguments):
    project.ingest()
    is_error, _ = await call(project, "search_notes", arguments)
    assert is_error


async def test_unknown_tool(project):
    is_error, text = await call(project, "nope", {})
    assert is_error
    assert "nope" in text


# Bug 11: queries used to be logged to a shared file in /tmp
@pytest.mark.parametrize(("level", "query_logged"), [("info", False), ("debug", True)])
def test_log_is_private_and_omits_queries(project, level, query_logged):
    project.ingest()
    log = project.root / "logs" / "server.log"
    configure_logging(log, level)
    Searcher(project.config).search("sourdough")
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    content = log.read_text()
    assert "Loaded the tfidf embedder" in content
    assert ("sourdough" in content) is query_logged


def test_serve_runs_the_configured_server(project, monkeypatch):
    served = []

    async def fake_serve(server):
        served.append(server.name)

    monkeypatch.setattr(server_module, "_serve", fake_serve)
    # In a thread, because asyncio.run() would disturb pytest-asyncio's event loop in this one
    thread = threading.Thread(target=server_module.serve, args=[project.config])
    thread.start()
    thread.join()
    assert served == ["notes-rag"]
    assert "Starting notes-rag" in project.config.log_file.read_text()
