import os
from langgraph.graph import StateGraph, START, END
from models.state import ProposalWorkflowState
from agents.proposal_agent import ProposalAgent
from utils.logger import get_logger

logger = get_logger("proposal_workflow")


# 1. Define Node Function

def generate_proposal_node(state: ProposalWorkflowState) -> ProposalWorkflowState:
    logger.info("\n--- [NODE] Proposal Agent: Generating Draft ---")
    agent = ProposalAgent()
    draft = agent.generate_draft(state["tender_name"], state["requirement_clause"])
    state["proposal_draft"] = draft
    state["logs"].append("Proposal Agent completed drafting.")
    return state


# 2. Build Graph

workflow = StateGraph(ProposalWorkflowState)

workflow.add_node("proposal_writer", generate_proposal_node)
workflow.add_edge(START, "proposal_writer")
workflow.add_edge("proposal_writer", END)

proposal_flow = workflow.compile()


# 3. Export Visual Graph Layout

try:
    os.makedirs("outputs", exist_ok=True)
    png_data = proposal_flow.get_graph().draw_mermaid_png()
    with open("outputs/proposal_workflow_graph.png", "wb") as f:
        f.write(png_data)
    logger.info("Saved workflow graph visualization to: outputs/proposal_workflow_graph.png")
except Exception:
    try:
        mermaid_str = proposal_flow.get_graph().draw_mermaid()
        with open("outputs/proposal_workflow_graph.mmd", "w") as f:
            f.write(mermaid_str)
    except Exception:
        pass