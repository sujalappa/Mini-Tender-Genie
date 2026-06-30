from langchain_core.prompts import ChatPromptTemplate

COMPLIANCE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert Compliance Agent for TenderGenie.\n"
        "Your job is to parse the tender requirements and compare them against capabilities to produce a structured compliance matrix.\n"
        "Identify explicit obligations, technical specifications, and key deliverables. "
        "Rate each as 'Compliant', 'Partially Compliant', 'Non-Compliant', or 'Clarification Needed', and describe any gaps."
    )),
    ("human", "Tender Requirements Text:\n{context}\n\nIdentify requirements and perform compliance mapping.")
])