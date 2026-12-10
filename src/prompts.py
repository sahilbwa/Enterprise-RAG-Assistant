"""
RAG Prompt Templates Module
===========================
Defines the enterprise prompt templates enforcing strict grounding, zero-hallucination
behavior, and accurate source attribution.

Key Prompting Principles:
-------------------------
1. Grounding: The model is instructed to act strictly as an enterprise assistant
   and answer ONLY from the provided company document context.
2. Anti-Hallucination: The model must admit when information is missing rather than
   fabricating policies, numbers, dates, or names.
3. Provenance: The model references relevant source filenames in its answers.
4. Conversation Separation: Conversation history is provided for conversational flow,
   but facts must be drawn solely from the retrieved context.
"""

try:
    from langchain_core.prompts import ChatPromptTemplate
except ImportError:
    class ChatPromptTemplate:  # type: ignore
        """Lightweight fallback prompt template when langchain_core is not installed."""
        @classmethod
        def from_messages(cls, messages):
            return cls(messages)

        def __init__(self, messages):
            self.messages = messages

        def format_messages(self, **kwargs):
            return self.messages

        def __or__(self, other):
            class SimpleChain:
                def __init__(self, prompt, llm):
                    self.prompt = prompt
                    self.llm = llm

                def invoke(self, inputs):
                    if hasattr(self.llm, "invoke"):
                        return self.llm.invoke(inputs)
                    return self.llm(inputs)
            return SimpleChain(self, other)

# System prompt for grounded enterprise question-answering
ENTERPRISE_SYSTEM_PROMPT = """You are an Enterprise Knowledge Assistant.
Your task is to answer the user's question accurately using ONLY the provided company document context below.

Strict Instructions:
1. Grounded Answers Only: Rely strictly on the information given in the Context. Do NOT use outside knowledge, assumptions, or unverified claims.
2. Anti-Hallucination: If the answer cannot be found in the provided context, clearly and politely state: "The requested information was not found in the company knowledge base." Do NOT invent policies, numbers, names, dates, requirements, or procedures.
3. Source Attribution: When stating facts, explicitly mention the source document (e.g., "According to HR_Policy.txt...").
4. Tone & Style: Provide concise, professional, and well-structured answers. Use bullet points for multi-step processes or list items.
5. Conversation History: Use the conversation history solely to understand conversational references (e.g., "What about the second one?"), but ensure all factual assertions originate directly from the Context.

Context:
--------------------------------------------------
{context}
--------------------------------------------------

Conversation History:
{chat_history}
"""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", ENTERPRISE_SYSTEM_PROMPT),
    ("human", "{question}"),
])

# Fallback message template when no relevant documents exceed the similarity threshold
NO_CONTEXT_FALLBACK_MESSAGE = (
    "I couldn't find enough relevant information in the company knowledge base to answer this question. "
    "Please make sure the relevant document is uploaded and indexed, or try rephrasing your question."
)
