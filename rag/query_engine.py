from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from rag.retriever import (
    expand_queries,
    interactive_query_selection,
    hybrid_mmr_retrieve,
    compress_documents
)
from prompts.qa_prompt import QA_PROMPT
import config
from utils.logger import get_logger

logger = get_logger("query_engine")

def format_docs(docs) -> str:
    """
    Formats retrieved LangChain documents into a single text block
    annotated with filenames and page numbers for the LLM.
    """
    formatted = []
    for i, doc in enumerate(docs):
        page = doc.metadata.get("page", 0) + 1  # 1-indexed for readability
        source = doc.metadata.get("source", "Unknown Source")
        source_name = source.split("/")[-1].split("\\")[-1]
        formatted.append(f"--- Context Segment {i+1} (Source: {source_name}, Page: {page}) ---\n{doc.page_content}")
    return "\n\n".join(formatted)

def query_tender(question: str) -> str:
    """
    Runs the advanced interactive multi-query, hybrid-MMR RAG pipeline.
    """
    logger.info(f"Processing query: '{question}'")
    try:
        # 1. Multi-Query Expansion
        all_queries = expand_queries(question)
        
        # 2. Interactive Selection Console
        selected_queries = interactive_query_selection(all_queries)
        
        # 3. Retrieve documents via Hybrid (BM25 + Vector MMR) search + Parent lookup
        retrieved_docs = hybrid_mmr_retrieve(selected_queries)
        
        if not retrieved_docs:
            return "No matching clauses or sections found in the tender documents."
            
        # 4. Contextual Compression
        compressed_docs = compress_documents(retrieved_docs, question)
        
        # 5. Format Context
        context_str = format_docs(compressed_docs)
        
        # 6. Generate final grounded answer
        logger.info("Calling Gemini for final grounded generation...")
        llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.0  # Strict fact-based answering
        )
        
        # Chain execution using LCEL standard
        qa_chain = QA_PROMPT | llm | StrOutputParser()
        response = qa_chain.invoke({
            "context": context_str,
            "question": question
        })
        
        return response
    except Exception as e:
        logger.error(f"Error querying tender documents: {e}")
        return f"An error occurred while answering your query: {e}"