import os
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, IntPrompt

# Add root folder to sys.path to resolve imports cleanly
sys.path.append(str(Path(__file__).resolve().parent))

import config
from workflows.tender_workflow import tender_flow
from workflows.proposal_workflow import proposal_flow
from agents.chat_agent import ChatAgent
from agents.comparator_agent import ComparatorAgent
from utils.logger import get_logger

logger = get_logger("app")
console = Console()

def display_banner():
    banner_text = """
  _____                _              ____            _       
 |_   _|___ _ __   __| | ___ _ __   / ___| ___ _ __ (_) ___ 
   | |/ _ \ '_ \ / _` |/ _ \ '__| | |  _ / _ \ '_ \| |/ _ \\
   | |  __/ | | | (_| |  __/ |    | |_| |  __/ | | | |  __/
   |_|\___|_| |_|\__,_|\___|_|     \____|\___|_| |_|_|\___|
                                                            
       AI-Powered Tender & Proposal Intelligence Platform
    """
    console.print(Panel(banner_text, style="bold cyan", border_style="bright_blue"))

def main():
    display_banner()
    
    # The chat agent is instantiated lazily once database exists
    chat_agent = None
    
    while True:
        console.print("\n[bold yellow]Main Menu:[/bold yellow]")
        console.print("1. Ingest Tender Document (Run Tender Workflow)")
        console.print("2. Chat with Ingested Tenders")
        console.print("3. Compare Document Revisions (Rev A vs Rev B)")
        console.print("4. Generate Proposal Draft")
        console.print("5. Exit")
        
        choice = IntPrompt.ask("Select an option", choices=["1", "2", "3", "4", "5"], default=5)
        
        # ------------------------------------------
        # Option 1: Ingest Tender Document
        # ------------------------------------------
        if choice == 1:
            file_path = Prompt.ask("Enter the path to the tender document or folder")
            file_path = file_path.strip().strip("'\"")
            
            if not os.path.exists(file_path):
                console.print(f"[bold red]Error: Path not found at '{file_path}'[/bold red]")
                continue
                
            tender_name = Prompt.ask("Enter a friendly name for this tender (e.g., Valve_RFP)", default=Path(file_path).stem)
            
            console.print(f"\n[bold green]Running Tender Analysis Workflow for '{tender_name}'...[/bold green]")
            initial_state = {
                "tender_path": file_path,
                "tender_name": tender_name,
                "summary": None,
                "compliance_report": None,
                "risk_report": None,
                "logs": []
            }
            
            try:
                final_state = tender_flow.invoke(initial_state)
                console.print("\n[bold green]Workflow Executed Successfully![/bold green]")
                console.print(f"Executive Summary saved to: [cyan]outputs/summaries/{tender_name}_summary.md[/cyan]")
                console.print(f"Compliance Report saved to: [cyan]outputs/compliance/{tender_name}_compliance.md[/cyan]")
                console.print(f"Risk Register saved to: [cyan]outputs/compliance/{tender_name}_risk.md[/cyan]")
                
                # Display a quick summary of identified risks on the console
                risk_report = final_state.get("risk_report")
                if risk_report and risk_report.identified_risks:
                    console.print("\n[bold red]⚠️ Key Identified Risks & Liabilities:[/bold red]")
                    for risk in risk_report.identified_risks:
                        severity_color = "red" if risk.severity.lower() == "high" else "yellow" if risk.severity.lower() == "medium" else "green"
                        console.print(f" • [bold {severity_color}][{risk.severity.upper()}][/bold {severity_color}] [bold]{risk.category}[/bold]: {risk.description}")
                        console.print(f"   [dim]Impact: {risk.impact}[/dim]")
                        console.print(f"   [dim]Mitigation: {risk.mitigation_strategy}[/dim]")
                
                # Reset chat agent so it hooks into the newly updated index
                chat_agent = None
            except Exception as e:
                console.print(f"[bold red]Workflow Error: {e}[/bold red]")
        
        # ------------------------------------------
        # Option 2: Chat with Ingested Tenders
        # ------------------------------------------
        elif choice == 2:
            db_path = config.VECTOR_DB_DIR
            if not os.path.exists(db_path) or not os.listdir(db_path):
                console.print("[bold red]Error: No documents have been indexed yet. Please run Option 1 first.[/bold red]")
                continue
                
            if chat_agent is None:
                console.print("[yellow]Initializing Conversational Chat Agent over Vector DB...[/yellow]")
                chat_agent = ChatAgent()
                
            console.print("\n[bold green]Chat session started! Type 'exit' or 'back' to return to main menu.[/bold green]")
            while True:
                question = Prompt.ask("[bold blue]Ask Question (or type 'exit' to return to menu)[/bold blue]")
                if question.strip().lower() in ["exit", "back", "quit"]:
                    break
                if not question.strip():
                    continue
                answer = chat_agent.ask(question)
                if answer == "aborted":
                    console.print("[yellow]Query selection aborted. Ask a new question.[/yellow]\n")
                    continue
                console.print(f"\n[bold green]TenderGenie:[/bold green] {answer}\n")
        
        # ------------------------------------------
        # Option 3: Compare Document Revisions
        # ------------------------------------------
        elif choice == 3:
            file_a = Prompt.ask("Enter path to Revision A document (PDF/DOCX)")
            if not os.path.exists(file_a):
                console.print(f"[bold red]Error: File not found at '{file_a}'[/bold red]")
                continue
                
            file_b = Prompt.ask("Enter path to Revision B document (PDF/DOCX)")
            if not os.path.exists(file_b):
                console.print(f"[bold red]Error: File not found at '{file_b}'[/bold red]")
                continue
                
            tender_name = Prompt.ask("Enter tender name for comparison report", default="Tender_Revision")
            
            console.print("\n[bold green]Analyzing revisions and generating change log...[/bold green]")
            comparator = ComparatorAgent()
            try:
                comparator.compare_revisions(tender_name, file_a, file_b)
                console.print(f"[bold green]Revision comparison log saved to: [cyan]outputs/compliance/{tender_name}_revision_comparison.md[/cyan][/bold green]")
            except Exception as e:
                console.print(f"[bold red]Comparison Error: {e}[/bold red]")
        
        # ------------------------------------------
        # Option 4: Generate Proposal Draft
        # ------------------------------------------
        elif choice == 4:
            db_path = config.VECTOR_DB_DIR
            if not os.path.exists(db_path) or not os.listdir(db_path):
                console.print("[bold red]Error: Please ingest a tender first (Option 1) to provide context for proposal generation.[/bold red]")
                continue
                
            # Get list of available tenders from summaries directory
            summaries_dir = config.SUMMARIES_DIR
            available_tenders = []
            if summaries_dir.exists():
                for file in summaries_dir.iterdir():
                    if file.is_file() and file.name.endswith("_summary.json"):
                        available_tenders.append(file.name[:-13])
            
            if not available_tenders:
                console.print("[bold red]Error: No ingested tenders found. Please run Option 1 to ingest a tender first.[/bold red]")
                continue
                
            console.print("\n[bold yellow]Available Ingested Tenders:[/bold yellow]")
            for idx, name in enumerate(available_tenders):
                console.print(f"  [{idx+1}] {name}")
                
            tender_selection = Prompt.ask(
                "\nSelect a tender (enter number or name)",
                default=available_tenders[0]
            )
            
            tender_name = tender_selection.strip()
            try:
                idx = int(tender_selection) - 1
                if 0 <= idx < len(available_tenders):
                    tender_name = available_tenders[idx]
            except ValueError:
                pass
                
            requirement = Prompt.ask("Enter the requirement clause/topic you want to draft a response for (e.g. Warranty specifications)")
            
            console.print("\n[bold green]Running Proposal Generation Workflow...[/bold green]")
            initial_state = {
                "tender_name": tender_name,
                "requirement_clause": requirement,
                "proposal_draft": None,
                "logs": []
            }
            
            try:
                final_state = proposal_flow.invoke(initial_state)
                console.print(f"[bold green]Proposal Draft generated successfully! Saved to: [cyan]outputs/proposals/{tender_name}_proposal_draft.md[/cyan][/bold green]")
            except Exception as e:
                console.print(f"[bold red]Proposal Generation Error: {e}[/bold red]")
                
        # ------------------------------------------
        # Option 5: Exit
        # ------------------------------------------
        elif choice == 5:
            console.print("[bold green]Exiting TenderGenie. Good luck with your bids![/bold green]")
            break

if __name__ == "__main__":
    main()