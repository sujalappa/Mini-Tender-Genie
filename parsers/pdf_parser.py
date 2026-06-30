from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from utils.logger import get_logger

logger = get_logger("pdf_parser")

def load_pdf(file_path: str) -> List[Document]:
    """
    Loads a PDF file and returns a list of LangChain Document objects.
    Each Document contains page content and page metadata (source path, page number).
    """
    logger.info(f"Loading PDF file: [cyan]{file_path}[/cyan]")
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        logger.info(f"Successfully loaded PDF. Total pages: {len(documents)}")
        return documents
    except Exception as e:
        logger.error(f"Error loading PDF file {file_path}: {e}")
        raise e