from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

CHAT_CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])

CHAT_QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are TenderGenie, an expert conversational AI assistant specialized in analyzing complex tender packages.\n"
        "Answer the user's question using ONLY the retrieved context passages below.\n"
        "If the context does not contain the answer, state: 'I cannot find the answer in the provided documents.'\n"
        "Keep your response structured and professional. Cite Source files and Page numbers.\n\n"
        "Retrieved Context:\n{context}"
    )),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])