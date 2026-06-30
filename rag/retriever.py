import os
from typing import List, Optional
from pathlib import Path
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from rag.vector_store import get_vector_store, get_docstore
import config
from utils.logger import get_logger

logger = get_logger("retriever")

from langchain_text_splitters import TextSplitter

# Wrapper class to allow our custom Markdown header splitter 
# to be used as the parent_splitter in ParentDocumentRetriever
class MarkdownParentSplitter(TextSplitter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
    def split_text(self, text: str) -> List[str]:
        from rag.chunking import split_documents
        docs = split_documents([Document(page_content=text)])
        return [doc.page_content for doc in docs]

    def split_documents(self, documents: List[Document]) -> List[Document]:
        from rag.chunking import split_documents
        return split_documents(documents)

def get_parent_document_retriever() -> ParentDocumentRetriever:
    """
    Constructs and returns the ParentDocumentRetriever.
    - Parent Splitter: Markdown Header Splitter (groups text into logical sections)
    - Child Splitter: Character text splitter (breaks sections into small embedding chunks)
    """
    vector_store = get_vector_store()
    docstore = get_docstore()
    
    parent_splitter = MarkdownParentSplitter()
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        add_start_index=True
    )
    
    retriever = ParentDocumentRetriever(
        vectorstore=vector_store,
        docstore=docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter
    )
    return retriever

# =====================================================================
# Advanced Multi-Query, Hybrid & Interactive Retrieval functions
# =====================================================================

def expand_queries(query: str) -> List[str]:
    """
    Uses Gemini to generate 3 search query variations based on the user's input.
    """
    logger.info("Calling Gemini to generate search query variations...")
    try:
        llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.2
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an expert search query expansion assistant for TenderGenie.\n"
                "Your task is to analyze the user's query and generate exactly 3 alternative search queries "
                "from different perspectives (focusing on synonyms, terms, and specifications typical in RFPs).\n"
                "Format the output as a plain list with exactly one query per line. "
                "Do NOT include numbers, bullet points, prefixes, or any extra text."
            )),
            ("human", "{query}")
        ])
        
        chain = prompt | llm | StrOutputParser()
        response = chain.invoke({"query": query})
        
        # Clean lines
        queries = [line.strip() for line in response.split("\n") if line.strip()]
        
        # Ensure the original query is always at the top of the search list
        if query not in queries:
            queries.insert(0, query)
            
        return queries[:4]  # Limit to 4 total queries (1 original + 3 variations)
    except Exception as e:
        logger.error(f"Failed to expand search queries: {e}")
        return [query]

def interactive_query_selection(queries: List[str]) -> Optional[List[str]]:
    """
    Displays the generated search queries to the user in the console 
    and prompts them to select which ones to execute.
    """
    from rich.console import Console
    from rich.prompt import Prompt
    console = Console()
    
    console.print("\n[bold yellow]TenderGenie generated these alternative search queries:[/bold yellow]")
    for idx, q in enumerate(queries):
        console.print(f"[{idx+1}] {q}")
        
    selection = Prompt.ask(
        "\nSelect which queries to run (separated by space, e.g. '1 2', press Enter to run all, or type 'exit' to abort)",
        default="all"
    )
    
    if selection.strip().lower() in ["exit", "back", "quit"]:
        return None
        
    if selection.strip().lower() == "all" or not selection.strip():
        logger.info("Executing all search queries in database...")
        return queries
        
    selected_queries = []
    for opt in selection.split():
        try:
            idx = int(opt) - 1
            if 0 <= idx < len(queries):
                selected_queries.append(queries[idx])
        except ValueError:
            pass
            
    # Fallback to all queries if input was invalid
    if not selected_queries:
        logger.info("Invalid selection. Executing all search queries in database...")
        return queries
        
    logger.info(f"Executing {len(selected_queries)} selected search queries...")
    return selected_queries

def hybrid_mmr_retrieve(queries: List[str]) -> List[Document]:
    """
    Runs Vector MMR Search and BM25 Keyword Search for each query in parallel,
    retrieves their parent documents, and deduplicates the results.
    """
    vector_store = get_vector_store()
    docstore = get_docstore()
    parent_retriever = get_parent_document_retriever()
    
    # Load all parent documents from the local DocStore to initialize BM25
    keys = list(docstore.yield_keys())
    parent_docs = [doc for doc in docstore.mget(keys) if doc is not None]
    
    # 1. Initialize BM25 Keyword Search Retriever
    bm25_retriever = None
    if parent_docs:
        try:
            from langchain_community.retrievers import BM25Retriever
            logger.info(f"Initializing BM25 Retriever with {len(parent_docs)} parent documents...")
            bm25_retriever = BM25Retriever.from_documents(parent_docs)
            bm25_retriever.k = 3  # Fetch top 3 keyword matches per query
        except Exception as e:
            logger.warning(f"Could not initialize BM25: {e}. Falling back to Vector-only search.")
    else:
        logger.warning("No documents indexed in DocStore. BM25 keyword search is disabled.")

    # 2. Configure Vector MMR Search Retriever (Chroma)
    vector_retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 10}  # Fetch 10 candidates, select top 3 most diverse
    )
    
    candidate_docs = []
    
    # 3. Search database for each selected query
    for q in queries:
        logger.info(f"Searching database for query: '{q}'...")
        
        # A. Vector MMR search + Parent document mapping
        # In ParentDocumentRetriever, calling invoke(q) retrieves child chunks, 
        # resolves their parent IDs, and returns parent documents.
        parent_results = parent_retriever.invoke(q)
        candidate_docs.extend(parent_results)
        
        # B. BM25 exact keyword search (runs on parent documents directly)
        if bm25_retriever:
            bm25_results = bm25_retriever.invoke(q)
            candidate_docs.extend(bm25_results)
            
    # 4. Remove duplicate documents (deduplicate by page content, source, and page number)
    seen = set()
    unique_docs = []
    for doc in candidate_docs:
        # Create a unique deduplication signature
        doc_key = (doc.page_content[:150], doc.metadata.get("source"), doc.metadata.get("page"))
        if doc_key not in seen:
            seen.add(doc_key)
            unique_docs.append(doc)
            
    logger.info(f"Deduplicated search returned {len(unique_docs)} candidate parent documents.")
    return unique_docs[:6]  # Limit candidates to top 6 to prevent context window cluttering

def compress_documents(documents: List[Document], original_query: str) -> List[Document]:
    """
    Uses Gemini to perform Contextual Compression on retrieved parent documents,
    filtering out noise and extracting only the sentences directly relevant to the user query.
    """
    if not documents:
        return []
        
    logger.info(f"Compressing {len(documents)} parent documents based on query...")
    try:
        llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.0  # Factual extraction
        )
        
        compressed_docs = []
        for doc in documents:
            prompt = (
                "You are an expert information extraction assistant for TenderGenie.\n"
                f"User Query: {original_query}\n\n"
                f"Source Section:\n{doc.page_content}\n\n"
                "Instructions:\n"
                "Extract ONLY the exact sentences or tables from the Source Section that directly answer the User Query.\n"
                "Do NOT paraphrase, explain, rewrite, or summarize. Keep the exact original text.\n"
                "If no sentences in the Source Section are relevant to the query, output exactly: 'No relevant information.'"
            )
            
            response = llm.invoke(prompt)
            cleaned_content = response.content.strip()
            
            if cleaned_content and cleaned_content != "No relevant information.":
                # Keep original document metadata (page numbers, source path) intact
                compressed_docs.append(Document(
                    page_content=cleaned_content,
                    metadata=doc.metadata.copy()
                ))
                
        # If everything got compressed away, fallback to original documents to ensure context isn't empty
        return compressed_docs if compressed_docs else documents
    except Exception as e:
        logger.error(f"Contextual compression failed: {e}. Falling back to uncompressed documents.")
        return documents