#!/bin/bash
echo "MCP wrapper started at $(date)" >> /tmp/mcp_wrapper.log
cd /home/brad/mcp_rag_server
exec uv run mcp_rag_server/mcp_rag_server.py 2>> /tmp/mcp_wrapper.log
