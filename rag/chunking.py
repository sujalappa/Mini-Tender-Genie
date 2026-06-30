from typing import List
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import config
from utils.logger import get_logger

logger = get_logger("chunking")

def split_documents(documents: List[Document], chunk_size: int = None, chunk_overlap: int = None) -> List[Document]:
    """
    Splits Markdown documents using LangChain's built-in MarkdownHeaderTextSplitter
    to preserve document headers and structure.
    """
    size = chunk_size or config.CHUNK_SIZE
    overlap = chunk_overlap or config.CHUNK_OVERLAP
    
    logger.info("Splitting documents using built-in MarkdownHeaderTextSplitter...")
    
    # 1. Define Markdown headers to split on (representing #, ##, ### sections in Markdown)
    headers_to_split_on = [
        ("#", "Header1"),
        ("##", "Header2"),
        ("###", "Header3"),
        ("####", "Header4"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    
    # 2. Standard recursive character splitter used to subdivide very long sections
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        add_start_index=True
    )
    
    final_chunks = []
    
    for doc in documents:
        source_metadata = doc.metadata.copy()
        
        # Split document text based on Markdown headers
        header_splits = markdown_splitter.split_text(doc.page_content)
        
        for split in header_splits:
            # Combine split headers metadata with file metadata
            merged_metadata = source_metadata.copy()
            merged_metadata.update(split.metadata)
            
            # If the section content is small enough, keep it whole
            if len(split.page_content) <= size:
                final_chunks.append(
                    Document(page_content=split.page_content, metadata=merged_metadata)
                )
            else:
                # If a section is too long, sub-split it into chunks
                sub_docs = recursive_splitter.split_documents([
                    Document(page_content=split.page_content, metadata=merged_metadata)
                ])
                
                # Prepend the nested header context path to help retrieval quality
                for sub_doc in sub_docs:
                    headers_path = []
                    for h_key in ["Header1", "Header2", "Header3", "Header4"]:
                        if h_key in sub_doc.metadata:
                            headers_path.append(sub_doc.metadata[h_key])
                    
                    if headers_path:
                        prefix = f"[Section: {' > '.join(headers_path)}]\n"
                        sub_doc.page_content = prefix + sub_doc.page_content
                        
                    final_chunks.append(sub_doc)
                    
    logger.info(f"Markdown split created {len(final_chunks)} chunks.")
    return final_chunks