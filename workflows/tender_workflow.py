import os
from langgraph.graph import StateGraph, START, END
from models.state import TenderWorkflowState
from agents.reader_agent import ReaderAgent
from agents.summarizer_agent import SummarizerAgent
from agents.compliance_agent import ComplianceAgent
from agents.risk_agent import RiskAgent
from utils.logger import get_logger

logger = get_logger("tender_workflow")

# 1. Define Node Functions

def read_document_node(state: TenderWorkflowState) -> TenderWorkflowState:
    logger.info("\n--- [NODE] Reader Agent: Ingesting & Indexing ---")
    reader = ReaderAgent()
    reader.process_document(state["tender_path"])
    state["logs"].append("Reader Agent processed document.")
    return state

def summarize_node(state: TenderWorkflowState) -> TenderWorkflowState:
    logger.info("\n--- [NODE] Summarizer Agent: Creating Executive Summary ---")
    summarizer = SummarizerAgent()
    summary = summarizer.generate_summary(state["tender_name"])
    state["summary"] = summary
    state["logs"].append("Summarizer Agent generated summary.")
    return state

def compliance_node(state: TenderWorkflowState) -> TenderWorkflowState:
    logger.info("\n--- [NODE] Compliance Agent: Running Gap Analysis ---")
    compliance = ComplianceAgent()
    report = compliance.analyze_compliance(state["tender_name"])
    state["compliance_report"] = report
    state["logs"].append("Compliance Agent compiled compliance matrix.")
    return state

def risk_node(state: TenderWorkflowState) -> TenderWorkflowState:
    logger.info("\n--- [NODE] Risk Agent: Scanning Commercial Liabilities ---")
    risk_agent = RiskAgent()
    report = risk_agent.analyze_risks(state["tender_name"])
    state["risk_report"] = report
    state["logs"].append("Risk Agent compiled risk register.")
    return state


# 2. Build the LangGraph State Machine

workflow = StateGraph(TenderWorkflowState)

# Add Nodes
workflow.add_node("reader", read_document_node)
workflow.add_node("summarizer", summarize_node)
workflow.add_node("compliance", compliance_node)
workflow.add_node("risk", risk_node)

# Connect Edges
workflow.add_edge(START, "reader")
workflow.add_edge("reader", "summarizer")
workflow.add_edge("summarizer", "compliance")
workflow.add_edge("compliance", "risk")
workflow.add_edge("risk", END)

# Compile Graph
tender_flow = workflow.compile()


# 3. Export Visual Graph Layout

try:
    os.makedirs("outputs", exist_ok=True)
   
    png_data = tender_flow.get_graph().draw_mermaid_png()
    with open("outputs/tender_workflow_graph.png", "wb") as f:
        f.write(png_data)
    logger.info("Saved workflow graph visualization to: outputs/tender_workflow_graph.png")
except Exception as e:
   
    try:
        mermaid_str = tender_flow.get_graph().draw_mermaid()
        with open("outputs/tender_workflow_graph.mmd", "w") as f:
            f.write(mermaid_str)
        logger.info("Saved workflow graph Mermaid layout diagram to: outputs/tender_workflow_graph.mmd")
    except Exception as err:
        logger.warning(f"Could not generate workflow visual representation: {err}")