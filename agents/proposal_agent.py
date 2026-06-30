from langchain_google_genai import ChatGoogleGenerativeAI
from models.schemas import ProposalDraftSchema
from prompts.proposal_prompt import PROPOSAL_PROMPT
from utils.file_utils import save_text_file
from utils.logger import get_logger
import config

logger = get_logger("proposal_agent")

class ProposalAgent:
    def __init__(self):
        logger.info("Proposal Agent initialized.")
        self.llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.3
        )
        self.structured_llm = self.llm.with_structured_output(ProposalDraftSchema)
        
    def generate_draft(self, tender_name: str, requirement_clause: str) -> ProposalDraftSchema:
        """
        Retrieves matching requirements and searches for historical bids in the vector database
        to generate a winning response draft.
        """
        logger.info(f"Proposal Agent drafting response for: '{requirement_clause}'")
        
        # Load ParentDocumentRetriever
        from rag.retriever import get_parent_document_retriever
        retriever = get_parent_document_retriever()
        
        # 1. Retrieve requirement context from the tender
        logger.info("Retrieving requirement context from tender documents...")
        tender_docs = retriever.invoke(requirement_clause)
        requirements_context = "\n\n".join([doc.page_content for doc in tender_docs])
        
        # 2. Search for relevant historical response templates in the database
        logger.info("Searching for relevant historical proposal responses...")
        knowledge_query = f"proposal response for: {requirement_clause}"
        knowledge_docs = retriever.invoke(knowledge_query)
        knowledge_context = "\n\n".join([doc.page_content for doc in knowledge_docs])
        
        if not knowledge_context.strip():
            knowledge_context = "No direct historical responses found. Draft a professional response from scratch."
            
        logger.info("Calling Gemini to write proposal draft...")
        messages = PROPOSAL_PROMPT.format_messages(
            requirements=requirements_context,
            knowledge=knowledge_context
        )
        
        draft: ProposalDraftSchema = self.structured_llm.invoke(messages)
        
        # Merge with existing draft if it exists
        output_path_json = config.OUTPUTS_PROPOSALS_DIR / f"{tender_name}_proposal_draft.json"
        if output_path_json.exists():
            try:
                with open(output_path_json, "r", encoding="utf-8") as f:
                    existing_data = f.read()
                existing_draft = ProposalDraftSchema.model_validate_json(existing_data)
                
                # Merge sections: update if title matches (case-insensitive), otherwise append
                sections_map = {sec.section_title.lower().strip(): sec for sec in existing_draft.draft_sections}
                for new_sec in draft.draft_sections:
                    sections_map[new_sec.section_title.lower().strip()] = new_sec
                
                # Update draft sections
                draft.draft_sections = list(sections_map.values())
                logger.info(f"Merged new draft sections with existing sections. Total sections: {len(draft.draft_sections)}")
            except Exception as e:
                logger.warning(f"Could not merge with existing draft: {e}")
                
        # Save structured JSON
        save_text_file(draft.model_dump_json(indent=2), output_path_json)
        
        # Save Markdown Proposal File
        md_content = self._to_markdown(draft)
        output_path_md = config.OUTPUTS_PROPOSALS_DIR / f"{tender_name}_proposal_draft.md"
        save_text_file(md_content, output_path_md)
        
        logger.info(f"Proposal Agent draft complete. Saved to: {output_path_md}")
        return draft
        
    def _to_markdown(self, draft: ProposalDraftSchema) -> str:
        """Converts ProposalDraftSchema object to markdown."""
        sections = []
        for sec in draft.draft_sections:
            history = ", ".join(sec.historical_references) or "None"
            gaps = "\n".join([f"- [ ] {gap}" for gap in sec.gaps_to_fill]) or "None"
            sections.append(
                f"## {sec.section_title} (Ref: {sec.clause_reference})\n\n"
                f"{sec.draft_response}\n\n"
                f"**Reused History:** {history}\n\n"
                f"**Pending Gaps to Fill:**\n{gaps}\n"
            )
            
        sections_str = "\n---\n\n".join(sections)
        md = f"""# Proposal Draft: {draft.tender_title}

Below is the AI-generated draft proposal responses mapped to the tender clauses.

{sections_str}
"""
        return md
