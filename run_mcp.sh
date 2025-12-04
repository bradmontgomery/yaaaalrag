#!/bin/bash
echo "MCP wrapper started at $(date)" >> /tmp/mcp_wrapper.log
cd /home/brad/_mcp_rag_server
exec /home/brad/_mcp_rag_server/env/bin/python /home/brad/_mcp_rag_server/mcp_rag_server.py 2>> /tmp/mcp_wrapper.log
