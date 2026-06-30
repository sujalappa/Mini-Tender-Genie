from langchain_google_genai import GoogleGenerativeAIEmbeddings
import config
from utils.logger import get_logger

logger = get_logger("embeddings")

def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """
    Returns an instance of LangChain's GoogleGenerativeAIEmbeddings.
    """
    logger.info("Initializing Google Generative AI Embeddings model...")
    return GoogleGenerativeAIEmbeddings(
        model=config.EMBEDDING_MODEL_NAME,
        google_api_key=config.GOOGLE_API_KEY
    )