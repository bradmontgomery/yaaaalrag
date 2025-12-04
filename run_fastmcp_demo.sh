#!/bin/bash

echo "FastMCP Demo started at $(date)" >> /tmp/fast_mcp_demo.log
cd /home/brad/_mcp_rag_server && source /home/brad/_mcp_rag_server/env/bin/activate
exec /home/brad/_mcp_rag_server/env/bin/python /home/brad/_mcp_rag_server/fast_mcp_demo.py 2>> /tmp/fast_mcp_demo.log
