import os
from pathlib import Path
from typing import Union
from utils.logger import get_logger

logger = get_logger("file_utils")

def save_text_file(content: str, file_path: Union[str, Path]) -> Path:
    """Saves text content to a file, ensuring directories are created."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info(f"Saved file to [cyan]{path}[/cyan]")
    return path

def read_text_file(file_path: Union[str, Path]) -> str:
    """Reads and returns the content of a text file."""
    path = Path(file_path)
    if not path.exists():
        logger.error(f"File not found: {path}")
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def get_file_extension(file_path: Union[str, Path]) -> str:
    """Returns the lowercased extension of a file (e.g. '.pdf')."""
    return Path(file_path).suffix.lower()