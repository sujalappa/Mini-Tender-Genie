from langchain_core.prompts import ChatPromptTemplate

PROPOSAL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert Proposal Writer Agent for TenderGenie.\n"
        "Your task is to draft proposal response sections based on extracted tender requirements and relevant historical proposal knowledge.\n"
        "Adapt the language to match the tone of past winning bids while strictly addressing the compliance needs of the new requirement.\n"
        "Highlight any gaps where engineering or commercial data is missing to complete the draft."
    )),
    ("human", "Tender Requirements:\n{requirements}\n\nHistorical Proposal Knowledge:\n{knowledge}\n\nDraft the proposal response sections.")
])