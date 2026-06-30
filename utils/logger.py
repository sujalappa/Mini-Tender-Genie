import logging
from rich.logging import RichHandler

# Set up logging configuration using Rich for beautiful terminal outputs
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)]
)

logger = logging.getLogger("TenderMindAI")

def get_logger(name: str):
    """Returns a logger instance for the specified module name."""
    return logging.getLogger(f"TenderMindAI.{name}")