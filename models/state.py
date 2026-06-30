from typing import TypedDict, List, Optional
from models.schemas import SummarySchema, ComplianceReportSchema, RiskReportSchema, ProposalDraftSchema

class TenderWorkflowState(TypedDict):
    tender_path: str
    tender_name: str
    summary: Optional[SummarySchema]
    compliance_report: Optional[ComplianceReportSchema]
    risk_report: Optional[RiskReportSchema]
    logs: List[str]

class ProposalWorkflowState(TypedDict):
    tender_name: str
    requirement_clause: str
    proposal_draft: Optional[ProposalDraftSchema]
    logs: List[str]