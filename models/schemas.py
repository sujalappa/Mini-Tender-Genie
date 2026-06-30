from pydantic import BaseModel, Field
from typing import List, Optional


# 1. Summarizer Agent Schemas

class Milestone(BaseModel):
    event: str = Field(description="Name of the milestone event (e.g., Pre-bid meeting, Submission deadline, Clarification period)")
    date: str = Field(description="Date and time of the event")

class SummarySchema(BaseModel):
    tender_title: str = Field(description="Official title of the tender")
    tender_ref_number: Optional[str] = Field(None, description="Tender or RFP reference/identification number")
    issuer: str = Field(description="Issuing organization/authority name")
    submission_deadline: str = Field(description="Submission deadline date and time")
    scope_of_work: str = Field(description="Summary of the scope of supply or services required")
    key_milestones: List[Milestone] = Field(default=[], description="List of key dates and milestones")
    estimated_budget: Optional[str] = Field(None, description="Estimated project value or budget if mentioned")
    key_commercial_terms: List[str] = Field(default=[], description="Important commercial and legal terms (e.g., Liquidated damages, Payment terms, Performance bonds)")


# 2. Compliance Agent Schemas

class ComplianceItem(BaseModel):
    clause_number: str = Field(description="The section or clause number from the tender document (e.g., Section 4.2.1)")
    requirement_text: str = Field(description="The exact text or description of the requirement")
    compliance_status: str = Field(description="Compliance rating: Compliant, Partially Compliant, Non-Compliant, or Clarification Needed")
    gap_analysis: Optional[str] = Field(None, description="Details of any gaps between the requirement and capabilities")
    risk_level: str = Field(description="Risk level of non-compliance: Low, Medium, High")
    mitigation_recommendation: Optional[str] = Field(None, description="Recommended action to address compliance gap")

class ComplianceReportSchema(BaseModel):
    tender_title: str = Field(description="Tender Title")
    compliance_matrix: List[ComplianceItem] = Field(description="List of compliance evaluation items")


# 3. Risk Agent Schemas

class RiskItem(BaseModel):
    category: str = Field(description="Category of risk: Commercial, Technical, Legal, Operational, or Financial")
    description: str = Field(description="Detailed description of the identified risk")
    severity: str = Field(description="Severity: Low, Medium, High")
    impact: str = Field(description="Impact description of what happens if this risk occurs")
    mitigation_strategy: str = Field(description="Proposed mitigation action or response")

class RiskReportSchema(BaseModel):
    tender_title: str = Field(description="Tender Title")
    identified_risks: List[RiskItem] = Field(description="List of identified risks with analysis")


# 4. Proposal Agent Schemas

class ProposalSection(BaseModel):
    section_title: str = Field(description="Title of the response section (e.g., Technical Specifications, Scope of Supply)")
    clause_reference: str = Field(description="Tender clause number being responded to")
    draft_response: str = Field(description="Generated technical or commercial response text")
    historical_references: List[str] = Field(default=[], description="References to historical proposal files or clauses reused")
    gaps_to_fill: List[str] = Field(default=[], description="Information still needed from the engineering or sales team to finalize this section")

class ProposalDraftSchema(BaseModel):
    tender_title: str = Field(description="Tender Title")
    draft_sections: List[ProposalSection] = Field(description="Generated draft response sections")