# Mini-Tender-Genie: Advanced RAG-Powered RFP & Tender Intelligence Platform

Mini-Tender-Genie is an intelligent, agentic document analysis and proposal drafting platform designed for complex corporate bids, Requests for Proposals (RFPs), and tenders. Built using **LangChain**, **LangGraph**, **ChromaDB**, and **Google Gemini API**, it implements state-of-the-art Retrieval-Augmented Generation (RAG) paradigms to automate document summaries, compliance audits, and risk assessment workflows.

---

## Technical Architecture & RAG Methodologies

To support high-precision information extraction from large document packages, Mini-Tender-Genie utilizes a multi-tiered hybrid retrieval framework:

```
                      +-----------------------------+
                      |      User Search Query      |
                      +--------------+--------------+
                                     |
                                     v
                      +--------------+--------------+
                      |   Multi-Query Expansion     |
                      |   (Gemini generates 3 vars)  |
                      +--------------+--------------+
                                     |
                                     v
                      +--------------+--------------+
                      |   Human-in-the-Loop Filter  |
                      |   (User selects search vars)|
                      +--------------+--------------+
                                     |
                                     v
                      +--------------+--------------+
                      |     Hybrid Search Engine    |
                      |   (BM25 + Vector MMR)       |
                      +--------------+--------------+
                                     |
                                     v
                      +--------------+--------------+
                      |    Parent-Child Lookup      |
                      | (Child vectors -> Parent pg)|
                      +--------------+--------------+
                                     |
                                     v
                      +--------------+--------------+
                      |    Contextual Compressor    |
                      |  (Factual sentence filter)  |
                      +--------------+--------------+
                                     |
                                     v
                      +--------------+--------------+
                      |    Answering & Citation     |
                      | (Gemini generates answer)   |
                      +-----------------------------+
```

### 1. Parent-Child Chunking and Document Store
Standard chunking forces a trade-off: small chunks are best for semantic vector matching, but lose the broader structural context (such as headers and tables) required by the LLM. 
* **Our Solution**: We split documents into large, logical parent sections (based on markdown headers, approx. 1,500 characters) and save them to a zero-dependency local disk `SimpleFileStore`. Each parent is then split into overlapping child chunks (approx. 400 characters) which are embedded and stored in Chroma. 
* **Result**: Vector search runs over child chunks, but the retriever automatically maps matches back to the parent document. This gives the LLM the entire section context (headers, tables) for synthesis.

### 2. Hybrid Search (Vector MMR + BM25 Lexical)
* **Vector MMR**: The Chroma vector database uses **Maximum Marginal Relevance (MMR)** to search the vector space. MMR ensures that the retrieved chunks are both highly relevant to the query and diverse from one another, preventing context window clutter with redundant statements.
* **BM25 Lexical Search**: Runs exact keyword-matching over the documents. 
* **Reasoning**: While vector search excels at conceptual matches (matching "cost" with "price"), it frequently fails on exact alphanumeric codes, section identifiers (e.g., "Clause 4.2.1"), acronyms, and specific product models. BM25 guarantees that exact clause references are matched.

### 3. Multi-Query Expansion & Interactive Selection
* When a question is asked, the system reformulates it using the conversation history (resolving coreferences) and uses Gemini to expand it into 4 query variations.
* An interactive console prompt allows the user to select which variations to run (e.g., choosing only the most relevant ones, or typing `exit` to abort). This human-in-the-loop filter prevents running expensive search queries down irrelevant pathways.

### 4. Contextual Compression
* Once parent documents are retrieved, they are sent to a contextual compression layer before being fed to the final QA chain.
* Gemini extracts *only* the exact sentences or tables directly answering the query from each parent document, filtering out noise.
* **Reasoning**: Drastically reduces the context size, saves LLM input token costs, and prevents the LLM from hallucinating on unrelated details in the same section.

### 5. Resilient Page-by-Page Ingestion & Caching
* **PyMuPDF4LLM & PyMuPDF**: Converts native PDF text to structured Markdown, preserving tables and headers.
* **Gemini Vision OCR**: Standalone scanned images or image-only PDF pages are automatically sent to Gemini Vision for OCR transcription.
* **Diagram Transcription**: Images embedded inside text pages are extracted, described by Gemini Vision, and appended to the markdown output.
* **Local Page Cache**: Processes documents page-by-page and caches the extracted markdown. If a crash or network interruption occurs, the reader resumes instantly from the last processed page, saving time and API costs.

### 6. Multi-Agent Workflows via LangGraph
Mini-Tender-Genie orchestrates agent states using LangGraph. Ingestion triggers a compiled state machine:
1. **Reader Agent**: Ingests the raw document and indexes it in the vector DB.
2. **Summarizer Agent**: Retrieves the cover pages and key introduction blocks to extract metadata (Tender Reference Number, Title, Budget, Issuer) and writes a structured Executive Summary.
3. **Compliance Agent**: Compiles a compliance matrix evaluating required specifications against company capabilities.
4. **Risk Agent**: Scans commercial liabilities (limit of liability, penalties, liquidated damages) and generates a risk assessment register, printing key high-severity risks directly to the console.

---

## Repository Structure

```
├── agents/                     # Specialized AI Agents
│   ├── chat_agent.py           # Handles conversational history & QA
│   ├── compliance_agent.py     # Analyzes tender clauses for compliance gaps
│   ├── reader_agent.py         # Multi-format document parser & cache manager
│   ├── risk_agent.py           # Scans legal liabilities & commercial terms
│   └── summarizer_agent.py     # Generates executive summary & extracts metadata
├── rag/                        # Retrieval-Augmented Generation core layer
│   ├── chunking.py             # Markdown header & sub-chunk splitting logic
│   ├── embeddings.py           # Configures Google Generative AI Embeddings
│   ├── query_engine.py         # Formats documents for context feeding
│   ├── retriever.py            # Custom parent-child retriever & multi-query selection
│   └── vector_store.py         # Local Chroma DB and persistent SimpleFileStore
├── workflows/                  # LangGraph compiled state machines
│   ├── tender_workflow.py      # Core ingestion, compliance, & risk pipeline
│   └── proposal_workflow.py    # Bid proposal drafting workflow
├── models/                     # Pydantic schemas & TypedDict workflow states
├── prompts/                    # System instructions for LLM chains
├── utils/                      # File management, logging, & helpers
├── app.py                      # Interactive CLI entry point
├── test_chunking.py            # Diagnostic script for parent-child splits
└── requirements.txt            # Python dependencies
```

---

## Getting Started

### 1. Prerequisites
Create a virtual environment and install the required dependencies:
```bash
conda create -n eka_care python=3.11 -y
conda activate eka_care
pip install -r requirements.txt
```

### 2. Configure Environment
Create a `.env` file in the root directory and add your Google API Key:
```env
GOOGLE_API_KEY="your_gemini_api_key_here"
```

### 3. Run the Application
Start the interactive CLI:
```bash
python app.py
```
* **Option 1**: Ingest a PDF or Word document (e.g., place your PDF in `data/tenders/` and enter its path).
* **Option 2**: Chat with your ingested tenders using hybrid search and interactive query selection.
* **Option 3**: Compare document revisions (Rev A vs Rev B) to generate a detailed change log.
* **Option 4**: Draft bid proposal response sections cumulatively (generates and merges sections like Warranty, Payment Terms, etc. into a single draft).
