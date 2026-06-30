import os
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()


ROOT_DIR = Path(__file__).resolve().parent

# Configurable Paths
DATA_DIR = ROOT_DIR / "data"
TENDERS_DIR = DATA_DIR / "tenders"
PROPOSALS_DIR = DATA_DIR / "proposals"
VECTOR_DB_DIR = DATA_DIR / "vector_db"

OUTPUTS_DIR = ROOT_DIR / "outputs"
SUMMARIES_DIR = OUTPUTS_DIR / "summaries"
COMPLIANCE_DIR = OUTPUTS_DIR / "compliance"
OUTPUTS_PROPOSALS_DIR = OUTPUTS_DIR / "proposals"


for directory in [TENDERS_DIR, PROPOSALS_DIR, VECTOR_DB_DIR, SUMMARIES_DIR, COMPLIANCE_DIR, OUTPUTS_PROPOSALS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# API Configurations
# langchain-google-genai uses GOOGLE_API_KEY environment variable. 
# We fallback to GEMINI_API_KEY if defined.
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if not GOOGLE_API_KEY:
    print("Warning: GOOGLE_API_KEY or GEMINI_API_KEY is not set in your environment variables.")


# Model Definitions
# Embedding Model: standard gemini-embedding-2
EMBEDDING_MODEL_NAME = "models/gemini-embedding-2"

# LLM Model: standard gemini-2.5-flash (Gemini 2.5/3.5 Flash family) for all tasks
LLM_MODEL_NAME = "gemini-2.5-flash"
COMPLEX_LLM_MODEL_NAME = "gemini-2.5-flash"

# RAG Configurations
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 250
DEFAULT_TOP_K = 5