from langchain_google_genai import ChatGoogleGenerativeAI
from models.schemas import SummarySchema
from prompts.summary_prompt import SUMMARY_PROMPT
from utils.logger import get_logger
from utils.file_utils import save_text_file
import config

logger = get_logger("summarizer_agent")

class SummarizerAgent:
    def __init__(self):
        logger.info("Summarizer Agent initialized.")
        
        self.llm = ChatGoogleGenerativeAI(
            model=config.COMPLEX_LLM_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.1
        )
       
        self.structured_llm = self.llm.with_structured_output(SummarySchema)
        
    def generate_summary(self, tender_name: str) -> SummarySchema:
        """
        Retrieves key info from Chroma DB and generates a structured summary.
        """
        logger.info(f"Summarizer Agent starting summary generation for: {tender_name}")
        
        from rag.retriever import get_parent_document_retriever
        from rag.vector_store import get_docstore
        
        # 1. Retrieve first few pages (0, 1, 2) from docstore directly for cover/intro metadata
        docstore = get_docstore()
        keys = list(docstore.yield_keys())
        first_pages = []
        for k in keys:
            doc = docstore.mget([k])[0]
            if doc:
                page = doc.metadata.get("page")
                # Filter by pages 0, 1, 2 (first 3 pages of the document)
                if page is not None and page in [0, 1, 2]:
                    first_pages.append(doc)
        
        # Sort cover pages by page number
        first_pages.sort(key=lambda d: d.metadata.get("page", 0))
        
        # 2. Retrieve relevant chunks semantically
        retriever = get_parent_document_retriever()
        retriever.search_kwargs = {"k": 6}
        search_query = "RFP summary introduction, scope of work, key project milestones, submission deadlines, payment terms"
        relevant_docs = retriever.invoke(search_query)
        
        # 3. Combine and deduplicate documents to construct context
        all_docs = []
        seen_pages = set()
        
        # Add cover pages first
        for doc in first_pages:
            page_num = doc.metadata.get("page", 0)
            source = doc.metadata.get("source", "")
            page_key = (source, page_num)
            if page_key not in seen_pages:
                seen_pages.add(page_key)
                all_docs.append(doc)
                
        # Add semantic search results
        for doc in relevant_docs:
            page_num = doc.metadata.get("page", 0)
            source = doc.metadata.get("source", "")
            page_key = (source, page_num)
            if page_key not in seen_pages:
                seen_pages.add(page_key)
                all_docs.append(doc)
                
        # Format the context snippets
        context_text = ""
        for i, doc in enumerate(all_docs):
            page = doc.metadata.get("page", "Unknown")
            display_page = page + 1 if isinstance(page, int) else page
            source = doc.metadata.get("source", "Unknown")
            source_name = source.split("/")[-1].split("\\")[-1]
            context_text += f"\n[Snippet {i+1} - Source: {source_name}, Page: {display_page}]:\n{doc.page_content}\n"
            
        logger.info("Sending context to Gemini model for structured summary extraction...")
        
        
        messages = SUMMARY_PROMPT.format_messages(context=context_text)
        
        
        summary: SummarySchema = self.structured_llm.invoke(messages)
        
        
        output_path_json = config.SUMMARIES_DIR / f"{tender_name}_summary.json"
        save_text_file(summary.model_dump_json(indent=2), output_path_json)
        
       
        md_content = self._to_markdown(summary)
        output_path_md = config.SUMMARIES_DIR / f"{tender_name}_summary.md"
        save_text_file(md_content, output_path_md)
        
        logger.info(f"Summarizer Agent generated summary successfully. Markdown saved to: {output_path_md}")
        return summary
        
    def _to_markdown(self, summary: SummarySchema) -> str:
        """Converts the SummarySchema object to markdown."""
        milestones_str = "\n".join([f"- **{m.event}**: {m.date}" for m in summary.key_milestones])
        commercials_str = "\n".join([f"- {term}" for term in summary.key_commercial_terms])
        
        md = f"""# Executive Summary: {summary.tender_title}

**Tender Reference:** {summary.tender_ref_number or "N/A"}
**Issuer:** {summary.issuer}
**Submission Deadline:** {summary.submission_deadline}
**Estimated Budget:** {summary.estimated_budget or "Not Specified"}

## Scope of Work
{summary.scope_of_work}

## Key Milestones
{milestones_str or "No specific milestones identified."}

## Key Commercial & Legal Terms
{commercials_str or "No key commercial terms identified."}
"""
        return md