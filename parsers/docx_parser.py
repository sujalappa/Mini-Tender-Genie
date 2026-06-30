from typing import List
from langchain_community.document_loaders import Docx2txtLoader
from langchain_core.documents import Document
from utils.logger import get_logger

logger = get_logger("docx_parser")

def load_docx(file_path: str) -> List[Document]:
    """
    Loads a DOCX file and returns a list of LangChain Document objects.
    """
    logger.info(f"Loading DOCX file: [cyan]{file_path}[/cyan]")
    try:
        loader = Docx2txtLoader(file_path)
        documents = loader.load()
        logger.info(f"Successfully loaded DOCX. Total pages/sections: {len(documents)}")
        return documents
    except Exception as e:
        logger.error(f"Error loading DOCX file {file_path}: {e}")
        raise e