import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from core.vector_store import build_vector_store, get_retriever

load_dotenv()  # read GROQ_API_KEY from the .env file

RAG_MODEL = os.getenv("RAG_MODEL", "groq:openai/gpt-oss-20b")

SYSTEM_PROMPT = """You are an expert meeting assistant. Answer the user's question
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}"""


def get_llm():
    """Create the Groq chat model used to answer questions."""
    return init_chat_model(
        RAG_MODEL,
        temperature=0.3,
        max_tokens=1500,         # cap the answer size
        reasoning_effort="low",  # fewer "thinking" tokens, faster
        max_retries=6,           # on a 429 rate-limit error, wait and try again
    )


def format_docs(docs) -> str:
    """Join the retrieved chunks into one block of text for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(transcript: str):
    """Build the vector store for this meeting and return a question → answer chain."""
    vector_store = build_vector_store(transcript)
    retriever = get_retriever(vector_store, k=4)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )

    # Full LCEL RAG pipeline:
    # question → (find 4 matching chunks → join them) + (keep the question) → prompt → LLM → text
    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | get_llm()
        | StrOutputParser()
    )

    return rag_chain


def ask_question(rag_chain, question: str) -> str:
    """Ask one question and return the answer."""
    print(f"Question: {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}\n")
    return answer


# ---------- Quick test (run from the project root) ----------
#   uv run python -m core.rag_engine downloads\some_chunk.wav "question 1" "question 2"
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print('Usage: python -m core.rag_engine <chunk.wav or transcript.txt> "question" ["question" ...]')
    else:
        path, questions = sys.argv[1], sys.argv[2:]

        if path.endswith(".wav"):
            from core.transcriber import transcribe_all

            text = transcribe_all([path])
        else:
            with open(path, encoding="utf-8") as f:
                text = f.read()

        chain = build_rag_chain(text)   # build once, ask many questions
        print()
        for q in questions:
            ask_question(chain, q)