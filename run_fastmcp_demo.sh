#!/bin/bash

echo "FastMCP Demo started at $(date)" >> /tmp/fast_mcp_demo.log
cd /home/brad/mcp_rag_server
exec uv run python src/fast_mcp_demo.py 2>> /tmp/fast_mcp_demo.log
