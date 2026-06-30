import os
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

# Ensure imports work from current directory
sys.path.append(str(Path(__file__).resolve().parent))

import config
from agents.reader_agent import ReaderAgent
from rag.chunking import split_documents
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

console = Console()

def test_parent_child_chunking(file_path: str, p_size: int, p_overlap: int, c_size: int, c_overlap: int):
    # Clean file path input (strip quotes copy-pasted on Windows)
    file_path = file_path.strip().strip("'\"")
    
    if not os.path.exists(file_path):
        console.print(f"[bold red]Error: File not found at '{file_path}'[/bold red]")
        return
        
    console.print(f"\n[bold green]=== Parent-Child Chunking Test for: {Path(file_path).name} ===[/bold green]")
    console.print(f"Parent Size: [yellow]{p_size}[/yellow] chars | Overlap: [yellow]{p_overlap}[/yellow] chars (Markdown split)")
    console.print(f"Child Size: [yellow]{c_size}[/yellow] chars | Overlap: [yellow]{c_overlap}[/yellow] chars (Recursive split)\n")

    # 1. Load document (with page caching enabled in ReaderAgent)
    agent = ReaderAgent()
    console.print("[yellow]Loading document content (using cache if available)...[/yellow]")
    try:
        raw_docs = agent._get_documents_lazily(file_path)
    except Exception as e:
        console.print(f"[bold red]Error loading document: {e}[/bold red]")
        return

    if not raw_docs:
        console.print("[bold red]No text extracted from document.[/bold red]")
        return

    # Save combined raw Markdown
    os.makedirs("outputs", exist_ok=True)
    raw_md_path = f"outputs/{Path(file_path).stem}_raw_markdown.md"
    combined_md = "\n\n---\n\n".join([doc.page_content for doc in raw_docs])
    with open(raw_md_path, "w", encoding="utf-8") as f:
        f.write(combined_md)
    console.print(f"[bold green]Saved raw Markdown to: [cyan]{raw_md_path}[/cyan][/bold green]")

    # 2. Split into Parent Documents (Markdown split)
    console.print("[yellow]Generating Parent chunks...[/yellow]")
    parent_docs = split_documents(raw_docs, chunk_size=p_size, chunk_overlap=p_overlap)

    # 3. Split Parent Documents into Child Chunks
    console.print("[yellow]Generating Child chunks...[/yellow]")
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=c_size,
        chunk_overlap=c_overlap,
        add_start_index=True
    )
    
    child_chunks = child_splitter.split_documents(parent_docs)

    # 4. Save Parent Chunks File
    parents_md_path = f"outputs/{Path(file_path).stem}_parent_chunks.md"
    parents_str = []
    for idx, doc in enumerate(parent_docs):
        meta = doc.metadata
        page = meta.get("page", 0) + 1
        headers = [meta[h] for h in ["Header1", "Header2", "Header3", "Header4"] if h in meta]
        headers_str = " > ".join(headers) if headers else "No Headers"
        parents_str.append(
            f"## Parent Chunk {idx+1} (Page {page} | Section: {headers_str} | Length: {len(doc.page_content)} chars)\n\n"
            f"{doc.page_content}"
        )
    with open(parents_md_path, "w", encoding="utf-8") as f:
        f.write("\n\n---\n\n".join(parents_str))
    console.print(f"[bold green]Saved all Parent chunks to: [cyan]{parents_md_path}[/cyan][/bold green]")

    # 5. Save Child Chunks File
    childs_md_path = f"outputs/{Path(file_path).stem}_child_chunks.md"
    childs_str = []
    for idx, chunk in enumerate(child_chunks):
        meta = chunk.metadata
        page = meta.get("page", 0) + 1
        headers = [meta[h] for h in ["Header1", "Header2", "Header3", "Header4"] if h in meta]
        headers_str = " > ".join(headers) if headers else "No Headers"
        childs_str.append(
            f"## Child Chunk {idx+1} (Original Page {page} | Parent Section: {headers_str} | Length: {len(chunk.page_content)} chars)\n\n"
            f"{chunk.page_content}"
        )
    with open(childs_md_path, "w", encoding="utf-8") as f:
        f.write("\n\n---\n\n".join(childs_str))
    console.print(f"[bold green]Saved all Child chunks to: [cyan]{childs_md_path}[/cyan][/bold green]")

    # 6. Display Stats
    total_chars = sum(len(doc.page_content) for doc in raw_docs)
    console.print(Panel(
        f"• Total raw characters in file: {total_chars}\n"
        f"• Total Parent Chunks (logical sections): {len(parent_docs)}\n"
        f"• Total Child Chunks (embedding vectors): {len(child_chunks)}\n"
        f"• Ratio: Average of {len(child_chunks)/len(parent_docs):.1f} children per parent.",
        title="[bold cyan]Parent-Child Split Statistics[/bold cyan]",
        border_style="cyan"
    ))

    # 7. Preview first Parent and its children
    console.print("\n[bold yellow]--- Previewing First Parent and its Children ---[/bold yellow]\n")
    if parent_docs:
        first_parent = parent_docs[0]
        meta = first_parent.metadata
        headers = [meta[h] for h in ["Header1", "Header2", "Header3", "Header4"] if h in meta]
        headers_str = " > ".join(headers) if headers else "No Headers"
        
        # Display Parent Box
        console.print(Panel(
            first_parent.page_content,
            title=f"[bold green]Parent Chunk 1 (Page {meta.get('page', 0)+1} | {headers_str})[/bold green]",
            border_style="green",
            padding=(1, 2)
        ))
        
        # Display Children of this Parent
        parent_children = [c for c in child_chunks if c.metadata.get("start_index") is not None and c.metadata.get("section_header") == meta.get("section_header")]
        console.print(f"\n[bold yellow]Children derived from Parent Chunk 1 (Found: {len(parent_children)}):[/bold yellow]\n")
        
        for c_idx, child in enumerate(parent_children[:3]):  # Limit preview to first 3 children
            console.print(Panel(
                child.page_content,
                title=f"[bold blue]Child Chunk {c_idx+1} (Length: {len(child.page_content)} chars)[/bold blue]",
                border_style="blue",
                padding=(1, 1)
            ))

if __name__ == "__main__":
    # Walk tenders dir for files
    default_test_file = ""
    tenders_dir = config.TENDERS_DIR
    if tenders_dir.exists():
        files = [f for f in tenders_dir.iterdir() if f.suffix.lower() in ['.pdf', '.docx', '.png', '.jpg']]
        if files:
            default_test_file = str(files[0])
            
    file_path = input(f"Enter file path (Press enter to use default: {default_test_file}): ").strip()
    if not file_path:
        file_path = default_test_file
        
    p_size_input = input(f"Enter Parent chunk size (Press enter for default 1500): ").strip()
    p_size = int(p_size_input) if p_size_input else 1500
    
    p_overlap_input = input(f"Enter Parent chunk overlap (Press enter for default 250): ").strip()
    p_overlap = int(p_overlap_input) if p_overlap_input else 250

    c_size_input = input(f"Enter Child chunk size (Press enter for default 400): ").strip()
    c_size = int(c_size_input) if c_size_input else 400
    
    c_overlap_input = input(f"Enter Child chunk overlap (Press enter for default 50): ").strip()
    c_overlap = int(c_overlap_input) if c_overlap_input else 50

    if file_path:
        test_parent_child_chunking(file_path, p_size, p_overlap, c_size, c_overlap)
    else:
        console.print("[bold red]No files specified.[/bold red]")
