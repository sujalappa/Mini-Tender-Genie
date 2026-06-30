from langchain_google_genai import ChatGoogleGenerativeAI
from models.schemas import RiskReportSchema
from prompts.risk_prompt import RISK_PROMPT
from utils.logger import get_logger
from utils.file_utils import save_text_file
import config

logger = get_logger("risk_agent")

class RiskAgent:
    def __init__(self):
        logger.info("Risk Agent initialized.")
        self.llm = ChatGoogleGenerativeAI(
            model=config.COMPLEX_LLM_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.0
        )
        self.structured_llm = self.llm.with_structured_output(RiskReportSchema)
        
    def analyze_risks(self, tender_name: str) -> RiskReportSchema:
        """
        Retrieves risk, penalty, and liability clauses, analyzes them,
        and generates a structured risk assessment register.
        """
        logger.info(f"Risk Agent starting analysis for: {tender_name}")
        
        from rag.retriever import get_parent_document_retriever
        retriever = get_parent_document_retriever()
        retriever.search_kwargs = {"k": 6}
        
        # Search the database for clauses discussing damages, limits of liability, termination, and warranties
        search_query = "liquidated damages, penalties delay, liability limits, indemnification, warranty duration, payment terms, termination for convenience, force majeure"
        relevant_docs = retriever.invoke(search_query)
        
        context_text = ""
        for i, doc in enumerate(relevant_docs):
            page = doc.metadata.get("page", "Unknown")
            source = doc.metadata.get("source", "Unknown")
            source_name = source.split("/")[-1].split("\\")[-1]
            context_text += f"\n[Snippet {i+1} - Source: {source_name}, Page: {page}]:\n{doc.page_content}\n"
            
        logger.info("Calling Gemini for structured risk analysis...")
        messages = RISK_PROMPT.format_messages(context=context_text)
        report: RiskReportSchema = self.structured_llm.invoke(messages)
        
        # Save structured JSON
        output_path_json = config.COMPLIANCE_DIR / f"{tender_name}_risk.json"
        save_text_file(report.model_dump_json(indent=2), output_path_json)
        
        # Save human-readable Markdown Risk Register
        md_content = self._to_markdown(report)
        output_path_md = config.COMPLIANCE_DIR / f"{tender_name}_risk.md"
        save_text_file(md_content, output_path_md)
        
        logger.info(f"Risk Agent analysis complete. Register saved to: {output_path_md}")
        return report
        
    def _to_markdown(self, report: RiskReportSchema) -> str:
        """Converts RiskReportSchema to markdown."""
        rows = []
        for item in report.identified_risks:
            rows.append(
                f"### [{item.category}] Risk Assessment\n"
                f"- **Description:** {item.description}\n"
                f"- **Severity:** `{item.severity}`\n"
                f"- **Potential Impact:** {item.impact}\n"
                f"- **Mitigation Strategy:** {item.mitigation_strategy}\n"
            )
            
        risks_str = "\n".join(rows)
        md = f"""# Risk Assessment Register: {report.tender_title}

Below is the analyzed risk matrix covering legal, commercial, and technical risks identified in the tender package.

{risks_str or "No major risks identified."}
"""
        return md