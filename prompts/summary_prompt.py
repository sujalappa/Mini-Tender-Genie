from langchain_core.prompts import ChatPromptTemplate

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert Summarizer Agent for TenderGenie.\n"
        "Your job is to read the provided tender document sections and extract a structured executive summary.\n"
        "Ensure you capture the tender title, reference number, issuer, deadline, scope, milestone dates, estimated budget, and key commercial conditions.\n"
        "Only use information explicitly mentioned in the text. Do not make up facts."
    )),
    ("human", "Tender Context:\n{context}\n\nGenerate the executive summary based on this context.")
])