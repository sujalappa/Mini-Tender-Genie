import os
import base64
from typing import List, Generator
from pathlib import Path
import fitz  # PyMuPDF
import pymupdf4llm
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import (
    Docx2txtLoader,
    CSVLoader,
    UnstructuredExcelLoader
)
from utils.logger import get_logger
from utils.file_utils import get_file_extension
import config

logger = get_logger("reader_agent")

class ReaderAgent:
    def __init__(self):
        logger.info("Reader Agent initialized with Page-Level Caching.")
        self._vision_llm = None  # Lazy load to avoid API key checks on startup unless needed

    @property
    def vision_llm(self):
        if self._vision_llm is None:
            logger.info("Initializing ChatGoogleGenerativeAI Vision LLM...")
            self._vision_llm = ChatGoogleGenerativeAI(
                model=config.LLM_MODEL_NAME,
                google_api_key=config.GOOGLE_API_KEY,
                temperature=0.0
            )
        return self._vision_llm

    def _call_gemini_vision_ocr(self, base64_image: str, mime_type: str, label: str) -> str:
        """Calls Gemini Vision to OCR/Transcribe an entire scanned page."""
        logger.info(f"Calling Gemini Vision OCR for scanned page: {label}")
        try:
            message = HumanMessage(
                content=[
                    {
                        "type": "text", 
                        "text": (
                            "Perform high-accuracy OCR. Extract all visible text, numbers, "
                            "clauses, and tables from this scanned document page. "
                            "Preserve structural layout using markdown formatting where possible."
                        )
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}
                    }
                ]
            )
            response = self.vision_llm.invoke([message])
            return response.content
        except Exception as e:
            logger.error(f"Failed to OCR scanned page {label}: {e}")
            return ""

    def _call_gemini_vision_describe(self, base64_image: str, mime_type: str, label: str) -> str:
        """Calls Gemini Vision to describe an embedded diagram or drawing."""
        logger.info(f"Calling Gemini Vision to describe embedded figure: {label}")
        try:
            message = HumanMessage(
                content=[
                    {
                        "type": "text", 
                        "text": (
                            "You are analyzing a diagram, chart, schema, or image embedded inside a tender document. "
                            "Describe this visual element in detail. Extract any values, text labels, "
                            "dimensions, names, flowcharts, or specific parameters visible in this diagram."
                        )
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}
                    }
                ]
            )
            response = self.vision_llm.invoke([message])
            return response.content
        except Exception as e:
            logger.error(f"Failed to describe diagram {label}: {e}")
            return ""

    def _process_hybrid_pdf(self, file_path: str) -> List[Document]:
        """
        Parses a PDF page-by-page with local caching to allow resume on interrupt.
        """
        logger.info(f"Reader Agent running PyMuPDF4LLM Hybrid parser on: {file_path}")
        documents = []
        
        # Setup Cache Directory
        cache_dir = os.path.join(str(config.TENDERS_DIR), ".cache")
        os.makedirs(cache_dir, exist_ok=True)
        file_stem = Path(file_path).stem
        
        try:
            doc = fitz.open(file_path)
        except Exception as e:
            logger.error(f"Failed to open PDF: {e}")
            return []
            
        for page_num in range(len(doc)):
            page_cache_path = os.path.join(cache_dir, f"{file_stem}_page_{page_num + 1}.txt")
            
            # Check Page Cache
            if os.path.exists(page_cache_path):
                logger.info(f"Loaded Page {page_num + 1} from local cache.")
                with open(page_cache_path, "r", encoding="utf-8") as f:
                    page_text = f.read()
                
                documents.append(Document(
                    page_content=page_text,
                    metadata={"source": file_path, "page": page_num, "type": "text_page_cached"}
                ))
                continue
                
            page = doc[page_num]
            text = page.get_text()
            page_text = ""
            
            # 1. Scanned Page Check
            if len(text.strip()) < 100:
                logger.info(f"Page {page_num + 1} is image-only/scanned. Running Gemini OCR...")
                pix = page.get_pixmap(dpi=150)
                image_bytes = pix.tobytes("png")
                base64_image = base64.b64encode(image_bytes).decode("utf-8")
                
                ocr_text = self._call_gemini_vision_ocr(base64_image, "image/png", f"Page {page_num + 1}")
                page_text = ocr_text
            else:
                # 2. Text-based Page -> Convert to Markdown via pymupdf4llm
                logger.info(f"Page {page_num + 1} is text-based. Converting to Markdown...")
                try:
                    page_markdown = pymupdf4llm.to_markdown(file_path, pages=[page_num])
                except Exception as e:
                    logger.warning(f"pymupdf4llm failed for page {page_num+1}. Fallback to plain text: {e}")
                    page_markdown = text
                
                page_text = page_markdown
                
                # Check for embedded images
                image_list = page.get_images(full=True)
                if image_list:
                    logger.info(f"Found {len(image_list)} embedded images on Page {page_num + 1}. Transcribing...")
                    for img_idx, img_info in enumerate(image_list):
                        xref = img_info[0]
                        try:
                            base_image = doc.extract_image(xref)
                            image_bytes = base_image["image"]
                            image_ext = base_image["ext"]
                            
                            base64_image = base64.b64encode(image_bytes).decode("utf-8")
                            mime_type = f"image/{image_ext}" if image_ext in ["png", "jpg", "jpeg"] else "image/png"
                            
                            description = self._call_gemini_vision_describe(
                                base64_image, mime_type, f"Image {img_idx + 1} on Page {page_num + 1}"
                            )
                            if description:
                                page_text += f"\n\n[Embedded Diagram Description (Image {img_idx + 1}):\n{description}]\n\n"
                        except Exception as e:
                            logger.error(f"Error extracting image {xref} on page {page_num + 1}: {e}")
            
            # Save extracted text to page cache
            if page_text.strip():
                with open(page_cache_path, "w", encoding="utf-8") as f:
                    f.write(page_text)
                    
            documents.append(Document(
                page_content=page_text,
                metadata={"source": file_path, "page": page_num, "type": "text_page_extracted"}
            ))
            
        doc.close()
        logger.info(f"Completed hybrid parsing. Extracted {len(documents)} pages.")
        return documents

    def _get_documents_lazily(self, file_path: str) -> List[Document]:
        """Loads a single file with local caching."""
        ext = get_file_extension(file_path)
        
        # Standalone images (PNG, JPG)
        if ext in [".png", ".jpg", ".jpeg", ".webp"]:
            cache_dir = os.path.join(str(config.TENDERS_DIR), ".cache")
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, f"{Path(file_path).stem}_image.txt")
            
            if os.path.exists(cache_path):
                logger.info(f"Loaded standalone image OCR from cache.")
                with open(cache_path, "r", encoding="utf-8") as f:
                    ocr_text = f.read()
            else:
                with open(file_path, "rb") as image_file:
                    image_bytes = image_file.read()
                    base64_image = base64.b64encode(image_bytes).decode("utf-8")
                mime_type = f"image/{ext.replace('.', '')}"
                ocr_text = self._call_gemini_vision_ocr(base64_image, mime_type, os.path.basename(file_path))
                if ocr_text.strip():
                    with open(cache_path, "w", encoding="utf-8") as f:
                        f.write(ocr_text)
            return [Document(page_content=ocr_text, metadata={"source": file_path, "page": 0, "type": "standalone_image_ocr"})]
            
        # PDF
        elif ext == ".pdf":
            return self._process_hybrid_pdf(file_path)
            
        # Word Docs
        elif ext in [".docx", ".doc"]:
            loader = Docx2txtLoader(file_path)
            return list(loader.lazy_load())
            
        # CSV Tables
        elif ext == ".csv":
            loader = CSVLoader(file_path)
            return list(loader.lazy_load())
            
        # Excel sheets
        elif ext in [".xlsx", ".xls"]:
            loader = UnstructuredExcelLoader(file_path, mode="elements")
            return list(loader.lazy_load())
        else:
            logger.warning(f"Unsupported file format: {ext} for file '{file_path}'. Skipping.")
            return []

    def _lazy_load_path(self, path: str) -> Generator[Document, None, None]:
        """Recursively walks directories or handles single files, yielding Document objects."""
        if os.path.isfile(path):
            docs = self._get_documents_lazily(path)
            for doc in docs:
                yield doc
        elif os.path.isdir(path):
            logger.info(f"Scanning directory: [cyan]{path}[/cyan]")
            for root, _, files in os.walk(path):
                for file in files:
                    file_path = os.path.join(root, file)
                    docs = self._get_documents_lazily(file_path)
                    for doc in docs:
                        yield doc

    def process_document(self, path: str) -> List[Document]:
        """Loads documents lazily, splits them, and indexes them in ChromaDB."""
        logger.info(f"Reader Agent starting loading on path: [cyan]{path}[/cyan]")
        
        raw_documents = list(self._lazy_load_path(path))
        
        if not raw_documents:
            logger.warning(f"No readable text or images found in path: {path}")
            return []
            
        logger.info(f"Loaded {len(raw_documents)} raw document pages/sections.")
        
        # Index pages using ParentDocumentRetriever
        from rag.retriever import get_parent_document_retriever
        retriever = get_parent_document_retriever()
        
        logger.info("Splitting and indexing parent documents & child chunks...")
        retriever.add_documents(raw_documents, ids=None)
        
        logger.info(f"Reader Agent successfully completed Parent-Child indexing for: {path}")
        return raw_documents