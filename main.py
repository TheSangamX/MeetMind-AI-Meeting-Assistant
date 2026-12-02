from dotenv import load_dotenv

from core.extractor import extract_all
from core.rag_engine import build_rag_chain
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all
from utils.audio_processor import process_input

load_dotenv()


def run_pipeline(source: str, language: str = "english", on_step=None) -> dict:
    """
    Run the full MeetMind pipeline on a YouTube URL or a local audio/video file.
    on_step (optional): a function(step_number, message) the UI uses to show progress.
    """

    def report(step: int, message: str):
        """Print progress, and tell the UI too if it gave us an on_step function."""
        print(message)
        if on_step:
            on_step(step, message)

    # 1. Audio → 16 kHz mono WAV chunks
    report(1, "Preparing audio...")
    chunks = process_input(source)

    # 2. Chunks → one transcript
    report(2, f"Transcribing {len(chunks)} audio chunk(s)...")
    transcript = transcribe_all(chunks, language)
    print(f"Raw transcript (first 300 characters): {transcript[:300]}")

    # 3. Title + summary
    report(3, "Writing the title and summary...")
    title = generate_title(transcript)
    summary = summarize(transcript)

    # 4. Action items, decisions and open questions (one call per transcript part)
    report(4, "Extracting action items, decisions and questions...")
    insights = extract_all(transcript)

    # 5. Vector store + RAG chain for "chat with your meeting"
    report(5, "Preparing chat with your meeting...")
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": insights["action_items"],
        "key_decisions": insights["decisions"],
        "open_questions": insights["questions"],
        "rag_chain": rag_chain,
    }


if __name__ == "__main__":
    # CLI entry point
    source = input("Enter YouTube URL or local file path: ").strip().strip('"')   # remove quotes from "Copy as path"
    language = input("Language (english/hinglish): ").strip() or "english"
    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print(f"📌 Title: {result['title']}")
    print(f"\n📋 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
    print(f"\n❓ Open Questions:\n{result['open_questions']}")
    print("=" * 60)

    # Phase 2 — Chat with your meeting via RAG
    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = rag_chain.invoke(question)
        print(f"\n🤖 Assistant: {answer}\n")