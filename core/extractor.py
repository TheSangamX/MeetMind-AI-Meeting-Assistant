import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

load_dotenv()  # read GROQ_API_KEY from the .env file

EXTRACT_MODEL = os.getenv("EXTRACT_MODEL", "groq:openai/gpt-oss-20b")


# ---------- Output shape (Pydantic) ----------
class ActionItem(BaseModel):
    task: str = Field(description="What needs to be done")
    owner: str = Field(description="Who is responsible, or 'Not specified'")
    deadline: str = Field(description="When it is due, or 'Not specified'")


class MeetingInsights(BaseModel):
    action_items: list[ActionItem] = Field(description="Tasks someone agreed to do")
    decisions: list[str] = Field(description="Key decisions that were made")
    questions: list[str] = Field(description="Unresolved questions or topics needing follow-up")


SYSTEM_PROMPT = (
    "You are an expert meeting analyst. From this part of a meeting transcript, extract:\n"
    "1. Action items: the task, the owner (who is responsible) and the deadline. "
    "Write 'Not specified' if the owner or deadline is not mentioned.\n"
    "2. Key decisions that were made.\n"
    "3. Unresolved questions or topics needing follow-up.\n"
    "Only include what is actually said in the transcript. "
    "Use an empty list when nothing is found."
)


def get_llm():
    """Create the Groq chat model used for extraction."""
    return init_chat_model(
        EXTRACT_MODEL,
        temperature=0.2,         # very factual: extract, don't invent
        max_tokens=2000,         # cap the answer size
        reasoning_effort="low",  # fewer "thinking" tokens, faster
        max_retries=6,           # on a 429 rate-limit error, wait and try again
    )


def split_transcript(transcript: str) -> list:
    """Split the transcript into ~10,000-character parts (about 2,500 tokens each)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000,
        chunk_overlap=200,
    )
    return splitter.split_text(transcript)


# ---------- Turn lists into readable text ----------
def format_action_items(items: list) -> str:
    """Numbered list of action items with owner and deadline."""
    if not items:
        return "No action items found."

    lines = []
    for n, item in enumerate(items, start=1):
        lines.append(f"{n}. {item.task}\n   - Owner: {item.owner}\n   - Deadline: {item.deadline}")
    return "\n".join(lines)


def format_list(items: list, empty_message: str) -> str:
    """Simple numbered list, or a message when the list is empty."""
    if not items:
        return empty_message
    return "\n".join(f"{n}. {text}" for n, text in enumerate(items, start=1))


# ---------- Main function ----------
def extract_all(transcript: str) -> dict:
    """
    Extract action items, decisions and open questions in ONE call per transcript part.
    Returns a dict of ready-to-display text: action_items, decisions, questions.
    """
    llm = get_llm().with_structured_output(MeetingInsights, method="json_schema")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{text}"),
        ]
    )
    chain = prompt | llm

    action_items, decisions, questions = [], [], []

    chunks = split_transcript(transcript)
    for i, chunk in enumerate(chunks):
        print(f"Extracting insights from part {i + 1}/{len(chunks)}...")
        result = chain.invoke({"text": chunk})   # result is a MeetingInsights object

        action_items.extend(result.action_items)
        decisions.extend(result.decisions)
        questions.extend(result.questions)

    return {
        "action_items": format_action_items(action_items),
        "decisions": format_list(decisions, "No key decisions found."),
        "questions": format_list(questions, "No open questions found."),
    }


# ---------- Quick test (run from the project root) ----------
#   uv run python -m core.extractor downloads\some_chunk.wav   → transcribe, then extract
#   uv run python -m core.extractor transcript.txt             → extract from a saved transcript
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m core.extractor <chunk.wav or transcript.txt>")
    else:
        path = sys.argv[1]

        if path.endswith(".wav"):
            from core.transcriber import transcribe_all

            text = transcribe_all([path])
        else:
            with open(path, encoding="utf-8") as f:
                text = f.read()

        insights = extract_all(text)
        print("\nACTION ITEMS:\n" + insights["action_items"])
        print("\nKEY DECISIONS:\n" + insights["decisions"])
        print("\nOPEN QUESTIONS:\n" + insights["questions"])