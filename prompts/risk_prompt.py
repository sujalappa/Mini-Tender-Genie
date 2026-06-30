from langchain_core.prompts import ChatPromptTemplate

RISK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert Risk Agent for TenderGenie.\n"
        "Your job is to analyze the tender document sections to identify critical risks across legal, commercial, financial, and technical domains.\n"
        "Flag clauses with high liability, penalty structures (e.g. liquidated damages), severe performance bonds, or strict warranty conditions."
    )),
    ("human", "Tender Sections for Review:\n{context}\n\nIdentify and score risks, and suggest mitigations.")
])