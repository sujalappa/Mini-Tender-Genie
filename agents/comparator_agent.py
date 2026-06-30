from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from parsers.pdf_parser import load_pdf
from parsers.docx_parser import load_docx
from prompts.comparator_prompt import COMPARATOR_PROMPT  # <-- Imported here
from utils.file_utils import get_file_extension, save_text_file
from utils.logger import get_logger
import config

logger = get_logger("comparator_agent")

class ComparatorAgent:
    def __init__(self):
        logger.info("Comparator Agent initialized.")
        self.llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.0
        )
        self.chain = COMPARATOR_PROMPT | self.llm | StrOutputParser()
        
    def compare_revisions(self, tender_name: str, file_path_a: str, file_path_b: str) -> str:
        """
        Loads both revisions of a document, extracts content, performs comparative analysis,
        and saves a Markdown revision table.
        """
        logger.info(f"Comparator Agent comparing: [yellow]{file_path_a}[/yellow] vs [yellow]{file_path_b}[/yellow]")
        
        # Load Revision A
        ext_a = get_file_extension(file_path_a)
        docs_a = load_pdf(file_path_a) if ext_a == ".pdf" else load_docx(file_path_a)
        text_a = "\n".join([doc.page_content for doc in docs_a[:20]])
        
        # Load Revision B
        ext_b = get_file_extension(file_path_b)
        docs_b = load_pdf(file_path_b) if ext_b == ".pdf" else load_docx(file_path_b)
        text_b = "\n".join([doc.page_content for doc in docs_b[:20]])
        
        logger.info("Calling Gemini for revision comparison...")
        diff_report = self.chain.invoke({"text_a": text_a, "text_b": text_b})
        
        # Save comparison Markdown file
        output_path = config.COMPLIANCE_DIR / f"{tender_name}_revision_comparison.md"
        save_text_file(diff_report, output_path)
        
        logger.info(f"Comparator Agent completed comparison. Saved to: {output_path}")
        return diff_report