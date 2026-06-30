from langchain_google_genai import ChatGoogleGenerativeAI
from models.schemas import ComplianceReportSchema
from prompts.compliance_prompt import COMPLIANCE_PROMPT
from utils.logger import get_logger
from utils.file_utils import save_text_file
import config

logger = get_logger("compliance_agent")

class ComplianceAgent:
    def __init__(self):
        logger.info("Compliance Agent initialized.")
        self.llm = ChatGoogleGenerativeAI(
            model=config.COMPLEX_LLM_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.0
        )
        self.structured_llm = self.llm.with_structured_output(ComplianceReportSchema)
        
    def analyze_compliance(self, tender_name: str) -> ComplianceReportSchema:
        """
        Retrieves specifications and requirements, evaluates compliance, 
        and generates a structured compliance report.
        """
        logger.info(f"Compliance Agent starting analysis for: {tender_name}")
        
        from rag.retriever import get_parent_document_retriever
        retriever = get_parent_document_retriever()
        retriever.search_kwargs = {"k": 6}
        
        # Search the database for pages discussing technical requirements, warranties, and scopes
        search_query = "technical specifications, compliance matrix, project requirements, warranty conditions, testing inspection requirements, quality standards"
        relevant_docs = retriever.invoke(search_query)
        
        # Format the context snippets
        context_text = ""
        for i, doc in enumerate(relevant_docs):
            page = doc.metadata.get("page", "Unknown")
            source = doc.metadata.get("source", "Unknown")
            source_name = source.split("/")[-1].split("\\")[-1]
            context_text += f"\n[Snippet {i+1} - Source: {source_name}, Page: {page}]:\n{doc.page_content}\n"
            
        logger.info("Calling Gemini for structured compliance assessment...")
        messages = COMPLIANCE_PROMPT.format_messages(context=context_text)
        report: ComplianceReportSchema = self.structured_llm.invoke(messages)
        
        # Save structured JSON
        output_path_json = config.COMPLIANCE_DIR / f"{tender_name}_compliance.json"
        save_text_file(report.model_dump_json(indent=2), output_path_json)
        
        # Save human-readable Markdown Compliance Matrix
        md_content = self._to_markdown(report)
        output_path_md = config.COMPLIANCE_DIR / f"{tender_name}_compliance.md"
        save_text_file(md_content, output_path_md)
        
        logger.info(f"Compliance Agent analysis complete. Matrix saved to: {output_path_md}")
        return report
        
    def _to_markdown(self, report: ComplianceReportSchema) -> str:
        """Converts the ComplianceReportSchema object into a Markdown table."""
        rows = []
        for item in report.compliance_matrix:
            gap = item.gap_analysis or "None"
            mitigation = item.mitigation_recommendation or "N/A"
            rows.append(
                f"| {item.clause_number} | {item.requirement_text} | **{item.compliance_status}** | {gap} | {item.risk_level} | {mitigation} |"
            )
            
        table_rows = "\n".join(rows)
        md = f"""# Compliance Matrix: {report.tender_title}

Below is the structured compliance report mapping out extracted requirements and evaluations.

| Clause | Requirement | Status | Gap Analysis | Risk Level | Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- |
{table_rows}
"""
        return md