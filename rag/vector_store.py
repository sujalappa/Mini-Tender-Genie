import os
import pickle
import base64
from typing import List, Sequence, Tuple, Iterator, Optional
from langchain_core.stores import BaseStore
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from rag.embeddings import get_embedding_model
import config
from utils.logger import get_logger

logger = get_logger("vector_store")

# Custom zero-dependency persistent Document Store
class SimpleFileStore(BaseStore[str, Document]):
    def __init__(self, root_path: str):
        self.root_path = root_path
        os.makedirs(root_path, exist_ok=True)
        
    def _get_path(self, key: str) -> str:
        # Encode key into a safe filename
        safe_key = base64.urlsafe_b64encode(key.encode("utf-8")).decode("utf-8")
        return os.path.join(self.root_path, safe_key)

    def mget(self, keys: Sequence[str]) -> List[Optional[Document]]:
        values = []
        for key in keys:
            path = self._get_path(key)
            if os.path.exists(path):
                try:
                    with open(path, "rb") as f:
                        values.append(pickle.loads(f.read()))
                except Exception:
                    values.append(None)
            else:
                values.append(None)
        return values

    def mset(self, key_value_pairs: Sequence[Tuple[str, Document]]) -> None:
        for key, value in key_value_pairs:
            path = self._get_path(key)
            try:
                with open(path, "wb") as f:
                    f.write(pickle.dumps(value))
            except Exception as e:
                logger.error(f"Failed to save parent doc for key {key}: {e}")

    def mdelete(self, keys: Sequence[str]) -> None:
        for key in keys:
            path = self._get_path(key)
            if os.path.exists(path):
                os.remove(path)

    def yield_keys(self, prefix: Optional[str] = None) -> Iterator[str]:
        for filename in os.listdir(self.root_path):
            try:
                key = base64.urlsafe_b64decode(filename.encode("utf-8")).decode("utf-8")
                if prefix is None or key.startswith(prefix):
                    yield key
            except Exception:
                pass

def get_vector_store(persist_directory: Optional[str] = None) -> Chroma:
    """Gets/Initializes the Chroma Vector Store (stores child chunks)."""
    db_path = persist_directory or str(config.VECTOR_DB_DIR)
    embeddings = get_embedding_model()
    logger.info(f"Connecting to Chroma DB at: [cyan]{db_path}[/cyan]")
    return Chroma(
        persist_directory=db_path,
        embedding_function=embeddings
    )

def get_docstore() -> SimpleFileStore:
    """Gets/Initializes the local File Store (stores large parent documents)."""
    docstore_path = os.path.join(str(config.VECTOR_DB_DIR), "parent_docs")
    logger.info(f"Initializing persistent DocStore at: [cyan]{docstore_path}[/cyan]")
    return SimpleFileStore(docstore_path)