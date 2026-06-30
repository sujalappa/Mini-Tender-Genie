from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import ChatMessageHistory

from rag.query_engine import format_docs
from rag.retriever import (
    expand_queries,
    interactive_query_selection,
    hybrid_mmr_retrieve,
    compress_documents
)
from prompts.chat_prompt import CHAT_CONTEXTUALIZE_PROMPT, CHAT_QA_PROMPT
from utils.logger import get_logger
import config

logger = get_logger("chat_agent")

class ChatAgent:
    def __init__(self):
        logger.info("Chat Agent initialized with Advanced Interactive Retrieval.")
        self.llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.2
        )
        self.history = ChatMessageHistory()
        
        # Build the coreference resolution chain
        self.contextualize_q_chain = CHAT_CONTEXTUALIZE_PROMPT | self.llm | StrOutputParser()
        self.qa_chain = CHAT_QA_PROMPT | self.llm | StrOutputParser()
        
    def ask(self, question: str) -> str:
        """
        Runs the conversational Q&A loop using query expansion, interactive query selection,
        hybrid MMR search, and contextual compression.
        """
        logger.info(f"Chat Agent handling query: '{question}'")
        
        chat_history = self.history.messages
        
        # 1. Resolve coreference pronouns using history
        if chat_history:
            standalone_q = self.contextualize_q_chain.invoke({
                "chat_history": chat_history,
                "question": question
            })
            logger.info(f"Reformulated query based on chat context: '{standalone_q}'")
        else:
            standalone_q = question
            
        # 2. Multi-Query Expansion
        all_queries = expand_queries(standalone_q)
        
        # 3. Interactive Selection Console
        selected_queries = interactive_query_selection(all_queries)
        if selected_queries is None:
            return "aborted"
        
        # 4. Retrieve candidate documents using Hybrid MMR
        retrieved_docs = hybrid_mmr_retrieve(selected_queries)
        
        if not retrieved_docs:
            return "No matching clauses or sections found in the tender documents."
            
        # 5. Contextual Compression
        compressed_docs = compress_documents(retrieved_docs, standalone_q)
        
        # 6. Format Context
        context = format_docs(compressed_docs)
        
        # 7. Generate answer
        answer = self.qa_chain.invoke({
            "chat_history": chat_history,
            "context": context,
            "question": standalone_q
        })
        
        # 8. Update memory
        self.history.add_user_message(question)
        self.history.add_ai_message(answer)
        
        return answer