from mcp.server.fastmcp import FastMCP
from datetime import datetime, timezone
import os
import logging
import configparser

config = configparser.ConfigParser()
config.read(os.path.join(os.path.dirname(__file__), "config.ini"))

LOG_FILE = config.get("logging", "log_file")

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

mcp = FastMCP("UTC-date")


@mcp.tool()
def current_time_utc() -> str:
    """Get the current time in UTC"""
    logger.debug("Calling tool: current_time_utc")
    return datetime.now(tz=timezone.utc).strftime("%c")


if __name__ == "__main__":
    logger.info("Starting FastMCP server")
    mcp.run()
