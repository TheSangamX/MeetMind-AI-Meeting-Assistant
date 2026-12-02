import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()  # read GROQ_API_KEY from the .env file

SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", "groq:openai/gpt-oss-20b")


def get_llm():
    """Create the Groq chat model used for summaries and titles."""
    return init_chat_model(
        SUMMARY_MODEL,
        temperature=0.3,         # low = factual, sticks to what was said
        max_tokens=1500,         # cap the answer size (keeps us under Groq's 8000 tokens/min)
        reasoning_effort="low",  # gpt-oss "thinks" before answering; low = fewer tokens, faster
        max_retries=6,           # on a 429 rate-limit error, wait and try again
    )


def split_transcript(transcript: str) -> list:
    """Split a long transcript into ~3000-character chunks with a 200-character overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200,
    )
    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    """Map-reduce summary: summarize each chunk, then combine them into one final summary."""
    llm = get_llm()

    # ---------- MAP: summarize each chunk ----------
    map_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarize this portion of a meeting transcript concisely."),
            ("human", "{text}"),
        ]
    )
    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)

    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        print(f"Summarizing part {i + 1}/{len(chunks)}...")
        chunk_summaries.append(map_chain.invoke({"text": chunk}))

    combined = "\n\n".join(chunk_summaries)

    # ---------- REDUCE: combine all partial summaries ----------
    combine_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert meeting summarizer. Combine these partial summaries "
                "into one final professional meeting summary in bullet points.",
            ),
            ("human", "{text}"),
        ]
    )
    combine_chain = combine_prompt | llm | StrOutputParser()

    print("Combining into the final summary...")
    return combine_chain.invoke({"text": combined})


def generate_title(transcript: str) -> str:
    """Generate a short meeting title from the start of the transcript."""
    llm = get_llm()

    title_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Based on the meeting transcript, generate a short professional meeting title "
                "(max 8 words). Only return the title, nothing else.",
            ),
            ("human", "{text}"),
        ]
    )
    title_chain = title_prompt | llm | StrOutputParser()

    # The first 2000 characters are usually enough to know the topic
    return title_chain.invoke({"text": transcript[:2000]}).strip()


# ---------- Quick test (run from the project root) ----------
#   uv run python -m core.summarizer downloads\some_chunk.wav   → transcribe, then summarize
#   uv run python -m core.summarizer transcript.txt             → summarize a saved transcript
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m core.summarizer <chunk.wav or transcript.txt>")
    else:
        path = sys.argv[1]

        if path.endswith(".wav"):
            from core.transcriber import transcribe_all

            text = transcribe_all([path])
        else:
            with open(path, encoding="utf-8") as f:
                text = f.read()

        print(f"\nTranscript length: {len(text)} characters\n")
        print("TITLE:", generate_title(text))
        print("\nSUMMARY:\n" + summarize(text))